package main

import (
	"crypto/sha256"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"
)

// Delete removes an entry and everything that hangs off it.
func (s *Store) Delete(ids ...string) error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	for _, id := range ids {
		for _, q := range []string{
			`DELETE FROM vectors WHERE entry_id = ?`,
			`DELETE FROM tags WHERE entry_id = ?`,
			`DELETE FROM links WHERE src = ? OR dst = ?`,
			`DELETE FROM files WHERE entry_id = ?`,
			`UPDATE entries SET closed_by = '' WHERE closed_by = ?`,
			`DELETE FROM entries WHERE id = ?`,
		} {
			args := []any{id}
			if strings.Count(q, "?") == 2 {
				args = append(args, id)
			}
			if _, err := tx.Exec(q, args...); err != nil {
				return err
			}
		}
	}
	return tx.Commit()
}

// Remove deletes entries for good (jrnl rm), then rewrites the database and
// truncates the write-ahead log so the removed text is gone from disk and not
// only unlisted.
func (s *Store) Remove(ids []string) error {
	if err := s.Delete(ids...); err != nil {
		return err
	}
	if _, err := s.db.Exec(`VACUUM`); err != nil {
		return fmt.Errorf("removed, but the database was not rewritten (VACUUM): %w", err)
	}
	// A checkpoint that another process's read holds up says so in its
	// answer, not as an error; the old pages would then stay in the log.
	var busy, logged, done int
	for range 50 {
		if err := s.db.QueryRow(`PRAGMA wal_checkpoint(TRUNCATE)`).Scan(&busy, &logged, &done); err != nil {
			return fmt.Errorf("removed, but the write-ahead log was not emptied: %w", err)
		}
		if busy == 0 {
			return nil
		}
		time.Sleep(100 * time.Millisecond)
	}
	return errors.New("removed, but another process kept the write-ahead log busy for 5 s, so the text may still be in journal.db-wal; run `jrnl rm` on it again")
}

// Link sets the link from src to dst, replacing its type if it has one.
func (s *Store) Link(src, dst, typ string) error {
	if src == dst {
		return fmt.Errorf("an entry cannot link to itself")
	}
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if typ == "supersedes" {
		var cycle bool
		if err := tx.QueryRow(`WITH RECURSIVE prior(id) AS (
			SELECT ? UNION SELECT l.dst FROM links l JOIN prior ON l.src=prior.id WHERE l.type='supersedes'
		) SELECT EXISTS(SELECT 1 FROM prior WHERE id=?)`, dst, src).Scan(&cycle); err != nil {
			return err
		}
		if cycle {
			return errors.New("supersedes would create a cycle and hide every entry in it")
		}
	}
	if err := checkTarget(tx, dst); err != nil {
		return err
	}
	r, err := tx.Exec(`INSERT INTO links (src, dst, type) VALUES (?,?,?)
		ON CONFLICT (src, dst) DO UPDATE SET type = excluded.type
		WHERE links.type != 'closes'`, src, dst, typ)
	if err != nil {
		return err
	}
	n, err := r.RowsAffected()
	if err != nil {
		return err
	}
	if n == 0 {
		return errors.New("cannot replace a closing note's link to its task")
	}
	return tx.Commit()
}

// Unlink removes ordinary and superseding links in either direction.
// Closing notes are part of the task history, even after a reopen.
func (s *Store) Unlink(a, b string) (bool, error) {
	r, err := s.db.Exec(`DELETE FROM links WHERE type != 'closes' AND ((src = ? AND dst = ?) OR (src = ? AND dst = ?))`, a, b, b, a)
	if err != nil {
		return false, err
	}
	n, err := r.RowsAffected()
	return n > 0, err
}

func (s *Store) Insert(e Entry) error {
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if err := insertEntry(tx, e); err != nil {
		return err
	}
	return tx.Commit()
}

func checkTarget(tx *sql.Tx, id string) error {
	var found bool
	if err := tx.QueryRow("SELECT EXISTS(SELECT 1 FROM entries WHERE id=?)", id).Scan(&found); err != nil {
		return err
	}
	if !found {
		return fmt.Errorf("no entry %q", id)
	}
	return nil
}

func insertEntry(tx *sql.Tx, e Entry) error {
	if _, err := tx.Exec(`INSERT INTO entries (id, ts, project, session, author, kind, branch, commit_sha, title, body, status)
		VALUES (?,?,?,?,?,?,?,?,?,?,?)`,
		e.ID, e.TS, e.Project, e.Session, e.Author, e.Kind, e.Branch, e.Commit, e.Title, e.Body, e.Status); err != nil {
		return err
	}
	for _, t := range e.Tags {
		if _, err := tx.Exec(`INSERT OR IGNORE INTO tags VALUES (?,?)`, e.ID, t); err != nil {
			return err
		}
	}
	for typ, ids := range map[string][]string{"relates": e.Links, "supersedes": e.Supersedes, "closes": e.Closes} {
		for _, l := range ids {
			if err := checkTarget(tx, l); err != nil {
				return err
			}
			if _, err := tx.Exec(`INSERT OR IGNORE INTO links (src, dst, type) VALUES (?,?,?)`, e.ID, l, typ); err != nil {
				return err
			}
		}
	}
	for _, f := range e.Files {
		if _, err := tx.Exec(`INSERT OR IGNORE INTO files VALUES (?,?)`, e.ID, f); err != nil {
			return err
		}
	}
	return nil
}

type draft struct {
	Entry
	key, at string
}

type addResult struct {
	ID       string   `json:"id"`
	Created  bool     `json:"created"`
	Warnings []string `json:"warnings"`
}

// A batch may refer to an earlier member as @key. After a retry the
// referenced entry can have a different ID from this invocation's draft.
func (d *draft) resolveLinks(tx *sql.Tx, keys map[string]string) error {
	resolve := func(ref string) (string, error) {
		if key, ok := strings.CutPrefix(ref, "@"); ok {
			if id, found := keys[key]; found {
				return id, nil
			}
			return "", errors.New("unknown batch key, reference an earlier entry with @key")
		}
		if tx == nil {
			return "", fmt.Errorf("no entry %q", ref)
		}
		return resolveID(tx, ref)
	}
	for i, ref := range d.Links {
		id, err := resolve(ref)
		if err != nil {
			return fmt.Errorf("--link: %w", err)
		}
		if tx != nil {
			d.Links[i] = id
		}
	}
	for i, ref := range d.Supersedes {
		id, err := resolve(ref)
		if err != nil {
			return fmt.Errorf("--supersedes: %w", err)
		}
		if tx != nil {
			if slices.Contains(d.Links, id) {
				return fmt.Errorf("use only one of --link and --supersedes for %s", id)
			}
			d.Supersedes[i] = id
		}
	}
	return nil
}

// The immediate transaction serializes tag validation, reference resolution,
// retry checks and insertion. No successful IDs escape a failed batch.
func (s *Store) addAll(drafts []draft, batch, preview bool) ([]addResult, error) {
	tx, err := s.db.Begin()
	if err != nil {
		return nil, err
	}
	defer tx.Rollback()
	existing, err := tagCounts(tx)
	if err != nil {
		return nil, err
	}
	exact := make(map[string]int, len(existing))
	byStem := make(map[string]int, len(existing))
	for i, tag := range existing {
		exact[tag.Key] = i
		st := tagStem(tag.Key)
		if _, ok := byStem[st]; !ok {
			byStem[st] = i
		}
	}
	keys := map[string]string{}
	results := make([]addResult, len(drafts))
	for i, d := range drafts {
		if err := d.resolveLinks(tx, keys); err != nil {
			return nil, entryError(batch, i, err)
		}
		id, replay, err := insertDraft(tx, d)
		if err != nil {
			return nil, entryError(batch, i, err)
		}
		if d.key != "" {
			keys[d.key] = id
		}
		results[i] = addResult{ID: id, Created: !replay, Warnings: []string{}}
		if replay {
			continue
		}
		for _, tag := range d.Tags {
			if j, ok := exact[tag]; ok {
				existing[j].N++
				continue
			}
			st := tagStem(tag)
			if j, ok := byStem[st]; ok {
				prev := existing[j]
				return nil, entryError(batch, i, fmt.Errorf("--tag %q duplicates existing tag %q (%d entries); use --tag %s", tag, prev.Key, prev.N, prev.Key))
			}
			if sim := similarTags(tag, existing, 3); len(sim) > 0 {
				results[i].Warnings = append(results[i].Warnings, fmt.Sprintf("new tag %q (similar existing: %s)", tag, formatTagCounts(sim, 3)))
			}
			exact[tag], byStem[st] = len(existing), len(existing)
			existing = append(existing, Count{Key: tag, N: 1})
		}
	}
	if preview {
		return results, tx.Rollback()
	}
	if err := tx.Commit(); err != nil {
		return nil, err
	}
	return results, nil
}

// Retry receipts live in the same transaction as the entries. This
// additive table needs no migration for unkeyed journals. A v7 binary can
// still read, write, back up and remove entries (including their keys).
func insertDraft(tx *sql.Tx, d draft) (string, bool, error) {
	e := d.Entry
	if d.key == "" {
		return e.ID, false, insertEntry(tx, e)
	}
	if _, err := tx.Exec(`CREATE TABLE IF NOT EXISTS write_keys (
		key_hash BLOB PRIMARY KEY, entry_id TEXT NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
		request_hash BLOB NOT NULL
	)`); err != nil {
		return "", false, err
	}
	// Retries can run in another session or checkout. Compare the requested
	// journal content, not the generated ID, clock or execution environment.
	ordered := func(v []string) []string {
		if len(v) == 0 {
			return nil
		}
		v = slices.Clone(v)
		slices.Sort(v)
		return slices.Compact(v)
	}
	payload, err := json.Marshal([]any{e.Title, e.Body, e.Kind, e.Status, d.at, ordered(e.Tags), ordered(e.Files), ordered(e.Links), ordered(e.Supersedes)})
	if err != nil {
		return "", false, err
	}
	k, h := sha256.Sum256([]byte(d.key)), sha256.Sum256(payload)
	var id string
	var same bool
	err = tx.QueryRow(`SELECT entry_id,request_hash=? FROM write_keys WHERE key_hash=?`, h[:], k[:]).Scan(&id, &same)
	if err == nil {
		if !same {
			return "", false, fmt.Errorf("--key already used for different content in %s", id)
		}
		return id, true, nil
	}
	if !errors.Is(err, sql.ErrNoRows) {
		return "", false, err
	}
	if err := insertEntry(tx, e); err != nil {
		return "", false, err
	}
	if _, err := tx.Exec(`INSERT INTO write_keys (key_hash,entry_id,request_hash) VALUES (?,?,?)`, k[:], e.ID, h[:]); err != nil {
		return "", false, err
	}
	return e.ID, false, nil
}

// changeStatus saves the resolution and all status transitions together.
// A retry never erases an existing note or creates another copy.
func (s *Store) changeStatus(ids []string, status string, note *Entry) (string, bool, error) {
	tx, err := s.db.Begin()
	if err != nil {
		return "", false, err
	}
	defer tx.Rollback()
	var pending []string
	var prior string
	for _, id := range ids {
		var current, closedBy string
		if err := tx.QueryRow(`SELECT status,closed_by FROM entries WHERE id=?`, id).Scan(&current, &closedBy); err != nil {
			return "", false, err
		}
		if current != status || (note != nil && closedBy == "") {
			pending = append(pending, id)
			continue
		}
		if note != nil {
			var body string
			if err := tx.QueryRow(`SELECT body FROM entries WHERE id=?`, closedBy).Scan(&body); err != nil {
				return "", false, err
			}
			if body != note.Body || (prior != "" && prior != closedBy) {
				return "", false, fmt.Errorf("%s is already closed by %s; reopen it before replacing the resolution", id, closedBy)
			}
			prior = closedBy
		}
	}
	if len(pending) == 0 {
		return prior, false, nil
	}
	var closedAt, closedBy string
	if status == "closed" {
		closedAt = utc(now())
	}
	if note != nil {
		if prior != "" {
			return "", false, errors.New("some entries already have a resolution; close the remaining entries separately")
		}
		if err := insertEntry(tx, *note); err != nil {
			return "", false, err
		}
		closedBy = note.ID
	}
	for _, id := range pending {
		if _, err := tx.Exec(`UPDATE entries SET status=?,closed_at=?,closed_by=? WHERE id=?`, status, closedAt, closedBy, id); err != nil {
			return "", false, err
		}
	}
	return closedBy, note != nil, tx.Commit()
}
