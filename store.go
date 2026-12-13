package main

import (
	"crypto/rand"
	"database/sql"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	mrand "math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"time"

	_ "modernc.org/sqlite"
)

// Busy timeout comes before WAL so that a process waiting on another's lock
// waits instead of failing. _txlock=immediate makes every BEGIN take the write
// lock up front; a deferred transaction that upgrades later gets SQLITE_BUSY
// with no wait.
const dsnParams = "?_pragma=busy_timeout(15000)&_pragma=journal_mode(WAL)&_pragma=synchronous(NORMAL)&_pragma=foreign_keys(ON)&_txlock=immediate"

var schema = []string{
	`CREATE TABLE IF NOT EXISTS entries (
		id TEXT PRIMARY KEY,
		ts TEXT NOT NULL,
		project TEXT NOT NULL,
		session TEXT NOT NULL DEFAULT '',
		author TEXT NOT NULL,
		kind TEXT NOT NULL,
		branch TEXT NOT NULL DEFAULT '',
		commit_sha TEXT NOT NULL DEFAULT '',
		title TEXT NOT NULL,
		body TEXT NOT NULL,
		status TEXT NOT NULL DEFAULT '', -- '' (not tracked), open or closed
		closed_at TEXT NOT NULL DEFAULT '',
		closed_by TEXT NOT NULL DEFAULT '' -- the entry holding the closing note
	)`,
	`CREATE INDEX IF NOT EXISTS entries_ts ON entries(ts, id)`,
	`CREATE INDEX IF NOT EXISTS entries_kind_ts ON entries(kind, ts, id)`,
	`CREATE INDEX IF NOT EXISTS entries_status_ts ON entries(status, ts, id) WHERE status != ''`,
	`CREATE INDEX IF NOT EXISTS entries_session_ts ON entries(session, ts) WHERE session != ''`,
	`CREATE TABLE IF NOT EXISTS tags (
		entry_id TEXT NOT NULL REFERENCES entries(id),
		tag TEXT NOT NULL,
		PRIMARY KEY (entry_id, tag)
	)`,
	`CREATE INDEX IF NOT EXISTS tags_tag ON tags(tag, entry_id)`,
	// type: relates (--link), supersedes (src replaces dst: a thread of
	// decisions) or closes (a close note and the entry it closed).
	`CREATE TABLE IF NOT EXISTS links (
		src TEXT NOT NULL REFERENCES entries(id),
		dst TEXT NOT NULL,
		type TEXT NOT NULL DEFAULT 'relates',
		PRIMARY KEY (src, dst)
	)`,
	`CREATE INDEX IF NOT EXISTS links_dst ON links(dst)`,
	`CREATE TABLE IF NOT EXISTS files (
		entry_id TEXT NOT NULL REFERENCES entries(id),
		path TEXT NOT NULL,
		PRIMARY KEY (entry_id, path)
	)`,
	// One vector per entry and embedder revision. Keeping the embedder column
	// lets a future built-in model revision re-embed cleanly without mixing
	// vectors; `jrnl reindex --prune` removes older ones.
	`CREATE TABLE IF NOT EXISTS vectors (
		entry_id TEXT NOT NULL REFERENCES entries(id),
		embedder TEXT NOT NULL,
		vec BLOB NOT NULL,
		PRIMARY KEY (entry_id, embedder)
	)`,
	// deleted_gen increments on every DELETE from entries so jrnl serve can
	// detect deletes in O(1) without scanning all entry bodies; links_gen
	// increments on link mutations so superseded status stays current.
	`CREATE TABLE IF NOT EXISTS meta (
		k TEXT PRIMARY KEY,
		v INTEGER NOT NULL
	)`,
	`INSERT OR IGNORE INTO meta VALUES ('deleted_gen', 0)`,
	`INSERT OR IGNORE INTO meta VALUES ('links_gen', 0)`,
	`CREATE TRIGGER IF NOT EXISTS entries_after_delete AFTER DELETE ON entries BEGIN
		UPDATE meta SET v = v + 1 WHERE k = 'deleted_gen';
	END`,
	`CREATE TRIGGER IF NOT EXISTS links_after_insert AFTER INSERT ON links BEGIN
		UPDATE meta SET v = v + 1 WHERE k = 'links_gen';
	END`,
	`CREATE TRIGGER IF NOT EXISTS links_after_delete AFTER DELETE ON links BEGIN
		UPDATE meta SET v = v + 1 WHERE k = 'links_gen';
	END`,
	`CREATE TRIGGER IF NOT EXISTS links_after_update AFTER UPDATE ON links BEGIN
		UPDATE meta SET v = v + 1 WHERE k = 'links_gen';
	END`,
}

// 1: first release. 2: open/closed status on entries. 3: text embedders
// named by model and host. 4: media embedders named the same way. 5: typed
// links (relates, supersedes, closes). 6: vectors in their own table.
// 7: air-gapped text-only schema (drop assets, entry_assets, chunks, entries_fts;
// vectors keyed directly by entry_id).
const schemaVersion = 7

type Store struct {
	db          *sql.DB
	dir         string
	restoreLock *os.File
}

func journalHome() string {
	if h := os.Getenv("JRNL_HOME"); h != "" {
		return h
	}
	h, _ := os.UserHomeDir()
	return filepath.Join(h, ".journal")
}

// Keep the shared lock until SQLite closes. Restore replaces the file, so
// even a connection opened before the safety backup must not outlive the swap.
func lockJournal(dir string, mode int) (*os.File, error) {
	f, err := os.OpenFile(filepath.Join(dir, ".restore.lock"), os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(f.Fd()), mode); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}

// openLive also covers portfolio reads and backups that must skip migrations.
func openLive(dir, params string) (*Store, error) {
	lock, err := lockJournal(dir, syscall.LOCK_SH)
	if err != nil {
		return nil, err
	}
	db, err := sql.Open("sqlite", "file:"+filepath.Join(dir, "journal.db")+params)
	if err != nil {
		lock.Close()
		return nil, err
	}
	db.SetMaxOpenConns(1)
	return &Store{db: db, dir: dir, restoreLock: lock}, nil
}

func Open(project string) (*Store, error) {
	dir := filepath.Join(journalHome(), project)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	s, err := openLive(dir, dsnParams)
	if err != nil {
		return nil, err
	}
	ok := false
	defer func() {
		if !ok {
			s.Close()
		}
	}()
	db := s.db
	// Reads skip the write lock once the schema is in place. While another
	// process is creating the database, this read can fail with SQLITE_BUSY
	// without waiting (1 in 500 in the parallel test); the locked path below
	// waits, so any error falls through to it.
	var v int
	if err := db.QueryRow(`PRAGMA user_version`).Scan(&v); err == nil && v == schemaVersion {
		ok = true
		return s, nil
	}
	// Creation and upgrades run under an exclusive file lock so concurrent
	// openers serialize cleanly before pre-upgrade VACUUM INTO backups and
	// schema transactions.
	lockPath := filepath.Join(dir, ".upgrade.lock")
	lockFile, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", dir, err)
	}
	defer lockFile.Close()
	if err := syscall.Flock(int(lockFile.Fd()), syscall.LOCK_EX); err != nil {
		return nil, fmt.Errorf("lock %s: %w", dir, err)
	}
	defer syscall.Flock(int(lockFile.Fd()), syscall.LOCK_UN)

	if err := retryBusy(func() error {
		return db.QueryRow(`PRAGMA user_version`).Scan(&v)
	}); err != nil {
		return nil, fmt.Errorf("open %s: %w", dir, err)
	}
	if v > schemaVersion {
		return nil, fmt.Errorf("%s was written by a newer jrnl (schema %d, this jrnl knows %d)", dir, v, schemaVersion)
	}
	if v == schemaVersion {
		ok = true
		return s, nil // another process upgraded it while this one waited
	}
	// Back up existing journals before any schema migration alters or drops
	// tables. VACUUM INTO cannot run inside a transaction, so this happens
	// before db.Begin() while .upgrade.lock is held.
	if v > 0 && v < schemaVersion {
		prefix := fmt.Sprintf("pre-v%d-from-v%d", schemaVersion, v)
		if _, err := backupConn(db, dir, prefix); err != nil {
			return nil, fmt.Errorf("backup before upgrade: %w", err)
		}
	}

	var tx *sql.Tx
	if err := retryBusy(func() error {
		var berr error
		tx, berr = db.Begin()
		return berr
	}); err != nil {
		return nil, fmt.Errorf("open %s: %w", dir, err)
	}
	defer tx.Rollback()
	if err := tx.QueryRow(`PRAGMA user_version`).Scan(&v); err != nil {
		return nil, err
	}
	if v > schemaVersion {
		return nil, fmt.Errorf("%s was written by a newer jrnl (schema %d, this jrnl knows %d)", dir, v, schemaVersion)
	}
	if v == schemaVersion {
		ok = true
		return s, nil
	}
	if v > 0 {
		for _, c := range []struct{ table, col, def string }{
			{"entries", "status", "TEXT NOT NULL DEFAULT ''"},
			{"entries", "closed_at", "TEXT NOT NULL DEFAULT ''"},
			{"entries", "closed_by", "TEXT NOT NULL DEFAULT ''"},
			{"links", "type", "TEXT NOT NULL DEFAULT 'relates'"},
		} {
			if err := addColumn(tx, c.table, c.col, c.def); err != nil {
				return nil, fmt.Errorf("upgrade: %w", err)
			}
		}
		if v < 5 {
			// Before 5, links had no type. A close note's link to what it closed
			// is known from closed_by; every other link stays relates.
			if _, err := tx.Exec(`UPDATE links SET type = 'closes'
				WHERE EXISTS (SELECT 1 FROM entries e WHERE e.id = links.dst AND e.closed_by = links.src)`); err != nil {
				return nil, fmt.Errorf("upgrade: %w", err)
			}
		}
		if v < 7 {
			if _, err := tx.Exec(`CREATE TABLE vectors_v7 (
				entry_id TEXT NOT NULL REFERENCES entries(id),
				embedder TEXT NOT NULL,
				vec BLOB NOT NULL,
				PRIMARY KEY (entry_id, embedder)
			)`); err != nil {
				return nil, fmt.Errorf("upgrade: %w", err)
			}
			if v == 6 {
				if _, err := tx.Exec(`INSERT OR IGNORE INTO vectors_v7 (entry_id, embedder, vec)
					SELECT c.entry_id, v.embedder, v.vec
					FROM vectors v JOIN chunks c ON c.id = v.chunk_id
					WHERE c.modality = 'text'`); err != nil {
					return nil, fmt.Errorf("upgrade: %w", err)
				}
			} else {
				if err := addColumn(tx, "chunks", "embedder", "TEXT NOT NULL DEFAULT ''"); err != nil {
					return nil, fmt.Errorf("upgrade: %w", err)
				}
				if _, err := tx.Exec(`INSERT OR IGNORE INTO vectors_v7 (entry_id, embedder, vec)
					SELECT entry_id, embedder, vec FROM chunks
					WHERE modality = 'text' AND vec IS NOT NULL`); err != nil {
					return nil, fmt.Errorf("upgrade: %w", err)
				}
			}
			for _, q := range []string{
				`DROP INDEX IF EXISTS entries_ts`,
				`DROP INDEX IF EXISTS tags_tag`,
				`DROP TABLE IF EXISTS entry_assets`,
				`DROP TABLE IF EXISTS assets`,
				`DROP TABLE IF EXISTS entries_fts`,
				`DROP TABLE IF EXISTS vectors`,
				`DROP TABLE IF EXISTS chunks`,
				`ALTER TABLE vectors_v7 RENAME TO vectors`,
			} {
				if _, err := tx.Exec(q); err != nil {
					return nil, fmt.Errorf("upgrade: %w", err)
				}
			}
		}
	}
	for _, q := range schema {
		if _, err := tx.Exec(q); err != nil {
			return nil, fmt.Errorf("schema: %w", err)
		}
	}
	if _, err := tx.Exec(fmt.Sprintf(`PRAGMA user_version = %d`, schemaVersion)); err != nil {
		return nil, err
	}
	if err := tx.Commit(); err != nil {
		return nil, err
	}
	if v > 0 {
		// A jrnl serve of another version has this journal open with the
		// old schema's queries, and would fail every search from here on.
		// Asked to quit, it is replaced by the next command that needs one.
		sock := socketPath()
		if running, _, ok := runningServer(sock); ok && running != version {
			if r, err := socketClient(sock).Post("http://jrnl/quit", "", nil); err == nil {
				r.Body.Close()
			}
		}
	}
	ok = true
	return s, nil
}

func addColumn(tx *sql.Tx, table, col, def string) error {
	var n int
	if err := tx.QueryRow(`SELECT count(*) FROM pragma_table_info(?) WHERE name = ?`, table, col).Scan(&n); err != nil || n > 0 {
		return err
	}
	_, err := tx.Exec(`ALTER TABLE ` + table + ` ADD COLUMN ` + col + ` ` + def)
	return err
}

func escapeLike(s string) string {
	return strings.NewReplacer(`\`, `\\`, `%`, `\%`, `_`, `\_`).Replace(s)
}

func (s *Store) Close() error {
	return errors.Join(s.db.Close(), s.restoreLock.Close())
}

type Entry struct {
	ID           string   `json:"id"`
	TS           string   `json:"time"`
	Project      string   `json:"project"`
	Session      string   `json:"session,omitempty"`
	Author       string   `json:"author"`
	Kind         string   `json:"kind"`
	Branch       string   `json:"branch,omitempty"`
	Commit       string   `json:"commit,omitempty"`
	Title        string   `json:"title"`
	Body         string   `json:"body"`
	Status       string   `json:"status,omitempty"`
	ClosedAt     string   `json:"closed_at,omitempty"`
	ClosedBy     string   `json:"closed_by,omitempty"`
	Tags         []string `json:"tags,omitempty"`
	Links        []string `json:"links,omitempty"`
	LinkedFrom   []string `json:"linked_from,omitempty"`
	Files        []string `json:"files,omitempty"`
	Supersedes   []string `json:"supersedes,omitempty"`
	SupersededBy []string `json:"superseded_by,omitempty"`
	Closes       []string `json:"closes,omitempty"`
}

// Both a live connection and an active write transaction support reads.
type rowQuerier interface {
	Query(string, ...any) (*sql.Rows, error)
}

var errNoEntry = errors.New("no entry")

// Resolve accepts a full ID or a unique prefix.
func (s *Store) Resolve(prefix string) (string, error) {
	return resolveID(s.db, prefix)
}

func resolveID(q rowQuerier, prefix string) (string, error) {
	if strings.TrimSpace(prefix) == "" {
		return "", errors.New("entry ID cannot be empty")
	}
	rows, err := q.Query(`SELECT id FROM entries WHERE id LIKE ? || '%' ESCAPE '\' LIMIT 2`, escapeLike(strings.ToUpper(prefix)))
	if err != nil {
		return "", err
	}
	ids, err := scanIDs(rows)
	if err != nil {
		return "", err
	}
	switch len(ids) {
	case 0:
		return "", fmt.Errorf("%w %q", errNoEntry, prefix)
	case 1:
		return ids[0], nil
	}
	return "", fmt.Errorf("prefix %q matches more than one entry", prefix)
}

func (s *Store) Get(id string) (Entry, error) {
	var e Entry
	err := s.db.QueryRow(`SELECT id, ts, project, session, author, kind, branch, commit_sha, title, body, status, closed_at, closed_by
		FROM entries WHERE id = ?`, id).
		Scan(&e.ID, &e.TS, &e.Project, &e.Session, &e.Author, &e.Kind, &e.Branch, &e.Commit, &e.Title, &e.Body, &e.Status, &e.ClosedAt, &e.ClosedBy)
	if err != nil {
		return e, err
	}
	if e.Tags, err = s.strings(`SELECT tag FROM tags WHERE entry_id = ? ORDER BY tag`, id); err != nil {
		return e, err
	}
	if err = s.loadLinksOut([]string{id}, map[string]*Entry{id: &e}); err != nil {
		return e, err
	}
	if err = s.loadLinksIn([]string{id}, map[string]*Entry{id: &e}); err != nil {
		return e, err
	}
	if e.Files, err = s.strings(`SELECT path FROM files WHERE entry_id = ? ORDER BY path`, id); err != nil {
		return e, err
	}
	return e, nil
}

// getMany loads entries by ID in batch (5 queries per 500 IDs instead of
// 5 queries per entry), preserving the order of ids and skipping any that
// were deleted concurrently.
func (s *Store) getMany(ids []string) ([]Entry, error) {
	if len(ids) == 0 {
		return nil, nil
	}
	if len(ids) == 1 {
		e, err := s.Get(ids[0])
		if errors.Is(err, sql.ErrNoRows) {
			return nil, nil
		}
		if err != nil {
			return nil, err
		}
		return []Entry{e}, nil
	}
	byID := make(map[string]*Entry, len(ids))
	for start := 0; start < len(ids); start += 500 {
		batch := ids[start:min(start+500, len(ids))]
		marks := inMarks(len(batch))
		args := anyStrings(batch)

		rows, err := s.db.Query(`SELECT id, ts, project, session, author, kind, branch, commit_sha, title, body, status, closed_at, closed_by
			FROM entries WHERE id IN (`+marks+`)`, args...)
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			var e Entry
			if err := rows.Scan(&e.ID, &e.TS, &e.Project, &e.Session, &e.Author, &e.Kind, &e.Branch, &e.Commit, &e.Title, &e.Body, &e.Status, &e.ClosedAt, &e.ClosedBy); err != nil {
				rows.Close()
				return nil, err
			}
			byID[e.ID] = &e
		}
		if err := rows.Err(); err != nil {
			rows.Close()
			return nil, err
		}
		rows.Close()

		trows, err := s.db.Query(`SELECT entry_id, tag FROM tags WHERE entry_id IN (`+marks+`) ORDER BY entry_id, tag`, args...)
		if err != nil {
			return nil, err
		}
		for trows.Next() {
			var id, tag string
			if err := trows.Scan(&id, &tag); err != nil {
				trows.Close()
				return nil, err
			}
			if e := byID[id]; e != nil {
				e.Tags = append(e.Tags, tag)
			}
		}
		if err := trows.Err(); err != nil {
			trows.Close()
			return nil, err
		}
		trows.Close()

		if err := s.loadLinksOut(batch, byID); err != nil {
			return nil, err
		}
		if err := s.loadLinksIn(batch, byID); err != nil {
			return nil, err
		}

		frows, err := s.db.Query(`SELECT entry_id, path FROM files WHERE entry_id IN (`+marks+`) ORDER BY entry_id, path`, args...)
		if err != nil {
			return nil, err
		}
		for frows.Next() {
			var id, path string
			if err := frows.Scan(&id, &path); err != nil {
				frows.Close()
				return nil, err
			}
			if e := byID[id]; e != nil {
				e.Files = append(e.Files, path)
			}
		}
		if err := frows.Err(); err != nil {
			frows.Close()
			return nil, err
		}
		frows.Close()
	}
	out := make([]Entry, 0, len(byID))
	for _, id := range ids {
		if e := byID[id]; e != nil {
			out = append(out, *e)
		}
	}
	return out, nil
}

func (s *Store) loadLinksOut(ids []string, byID map[string]*Entry) error {
	rows, err := s.db.Query(`SELECT src, dst, type FROM links WHERE src IN (`+inMarks(len(ids))+`) ORDER BY src, dst`, anyStrings(ids)...)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var src, dst, typ string
		if err := rows.Scan(&src, &dst, &typ); err != nil {
			return err
		}
		if e := byID[src]; e != nil {
			if typ == "supersedes" {
				e.Supersedes = append(e.Supersedes, dst)
			} else {
				e.Links = append(e.Links, dst)
				if typ == "closes" {
					e.Closes = append(e.Closes, dst)
				}
			}
		}
	}
	return rows.Err()
}

func (s *Store) loadLinksIn(ids []string, byID map[string]*Entry) error {
	rows, err := s.db.Query(`SELECT dst, src, type FROM links WHERE dst IN (`+inMarks(len(ids))+`) ORDER BY dst, src`, anyStrings(ids)...)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		var dst, src, typ string
		if err := rows.Scan(&dst, &src, &typ); err != nil {
			return err
		}
		if e := byID[dst]; e != nil {
			if typ == "supersedes" {
				e.SupersededBy = append(e.SupersededBy, src)
			} else {
				e.LinkedFrom = append(e.LinkedFrom, src)
			}
		}
	}
	return rows.Err()
}

func inMarks(n int) string {
	return strings.TrimSuffix(strings.Repeat("?,", n), ",")
}

func anyStrings(ss []string) []any {
	out := make([]any, len(ss))
	for i, s := range ss {
		out[i] = s
	}
	return out
}

func (s *Store) strings(q string, args ...any) ([]string, error) {
	rows, err := s.db.Query(q, args...)
	if err != nil {
		return nil, err
	}
	return scanIDs(rows)
}

type Filter struct {
	Changed                             map[string]bool // nil for all paths, empty for a clean checkout
	Branch                              string
	Exclude                             []string
	literal                             string
	Current                             bool
	Kind, Session, Author, File, Status string
	Since, Until, On                    string // see parseWhen
	Tags                                []string
}

func utc(t time.Time) string { return t.UTC().Format(time.RFC3339) }

func (f Filter) where() (string, []any, error) {
	var cl []string
	var args []any
	add := func(c string, a ...any) { cl, args = append(cl, c), append(args, a...) }
	if f.Branch != "" {
		add("e.branch = ?", f.Branch)
	}
	if len(f.Exclude) > 0 {
		add("e.id NOT IN ("+inMarks(len(f.Exclude))+")", anyStrings(f.Exclude)...)
	}
	if f.literal != "" {
		add(`(instr(e.title,?)>0 OR instr(e.body,?)>0 OR
			EXISTS(SELECT 1 FROM files fl WHERE fl.entry_id=e.id AND instr(fl.path,?)>0) OR
			EXISTS(SELECT 1 FROM tags t WHERE t.entry_id=e.id AND instr(t.tag,?)>0))`, f.literal, f.literal, f.literal, f.literal)
	}
	if f.Current {
		add("NOT EXISTS (SELECT 1 FROM links l WHERE l.dst=e.id AND l.type='supersedes')")
		// Closing notes survive a reopen for history. Only a note that
		// still resolves a current task should be shown as current.
		add(`(NOT EXISTS (SELECT 1 FROM links l WHERE l.src=e.id AND l.type='closes')
			OR EXISTS (SELECT 1 FROM links l JOIN entries t ON l.dst=t.id
				WHERE l.src=e.id AND l.type='closes' AND t.closed_by=e.id
				AND NOT EXISTS (SELECT 1 FROM links r WHERE r.dst=t.id AND r.type='supersedes')))`)
	}
	if f.Kind != "" {
		add("e.kind = ?", f.Kind)
	}
	if f.Session != "" {
		add("e.session = ?", f.Session)
	}
	if f.Author != "" {
		add("e.author = ?", f.Author)
	}
	switch f.Status {
	case "":
	case "open", "closed":
		add("e.status = ?", f.Status)
	default:
		return "", nil, fmt.Errorf("--status is open or closed, not %q", f.Status)
	}
	if f.Changed != nil {
		// One SQL parameter even for a worktree with thousands of files.
		paths, err := json.Marshal(f.Changed)
		if err != nil {
			return "", nil, err
		}
		add(`EXISTS (SELECT 1 FROM files fl WHERE fl.entry_id=e.id AND
			(CASE WHEN substr(fl.path,1,2)='./' THEN substr(fl.path,3) ELSE fl.path END)
			IN (SELECT key FROM json_each(?)))`, string(paths))
	}
	if f.File != "" {
		// A bare file name matches it in any directory.
		path := fileReference(f.File)
		add("EXISTS (SELECT 1 FROM files fl WHERE fl.entry_id = e.id AND (fl.path = ? OR fl.path LIKE '%/' || ? ESCAPE '\\'))", path, escapeLike(path))
	}
	ref := now()
	if f.Since != "" {
		sp, err := parseWhen(f.Since, ref)
		if err != nil {
			return "", nil, fmt.Errorf("--since: %w", err)
		}
		add("e.ts >= ?", utc(sp.start))
	}
	if f.Until != "" {
		sp, err := parseWhen(f.Until, ref)
		if err != nil {
			return "", nil, fmt.Errorf("--until: %w", err)
		}
		if sp.end.Equal(sp.start) {
			add("e.ts <= ?", utc(sp.end)) // a point: up to and including it
		} else {
			add("e.ts < ?", utc(sp.end)) // a day, week or month: through its end
		}
	}
	if f.On != "" {
		sp, err := parseWhen(f.On, ref)
		if err != nil {
			return "", nil, fmt.Errorf("--on: %w", err)
		}
		if sp.end.Equal(sp.start) {
			return "", nil, fmt.Errorf("--on needs a day, week or month, not a point in time")
		}
		add("e.ts >= ? AND e.ts < ?", utc(sp.start), utc(sp.end))
	}
	for _, t := range f.Tags {
		add("EXISTS (SELECT 1 FROM tags t WHERE t.entry_id = e.id AND t.tag = ?)", t)
	}
	if len(cl) == 0 {
		return "1=1", nil, nil
	}
	return strings.Join(cl, " AND "), args, nil
}

// pinDates turns --since, --until and --on into exact instants, read in
// this process's clock and zone, so another process (jrnl serve, started
// earlier, perhaps elsewhere) filters the same entries.
func (f *Filter) pinDates() error {
	ref := now()
	var since, until time.Time
	if f.Since != "" {
		sp, err := parseWhen(f.Since, ref)
		if err != nil {
			return fmt.Errorf("--since: %w", err)
		}
		since = sp.start
	}
	// A point is included; a day, week or month runs through its end.
	last := func(sp span) time.Time {
		if sp.end.Equal(sp.start) {
			return sp.end
		}
		return sp.end.Add(-time.Nanosecond)
	}
	if f.Until != "" {
		sp, err := parseWhen(f.Until, ref)
		if err != nil {
			return fmt.Errorf("--until: %w", err)
		}
		until = last(sp)
	}
	if f.On != "" {
		sp, err := parseWhen(f.On, ref)
		if err != nil {
			return fmt.Errorf("--on: %w", err)
		}
		if sp.end.Equal(sp.start) {
			return fmt.Errorf("--on needs a day, week or month, not a point in time")
		}
		// Every bound holds: the later start, the earlier end.
		if since.IsZero() || sp.start.After(since) {
			since = sp.start
		}
		if end := last(sp); until.IsZero() || end.Before(until) {
			until = end
		}
		f.On = ""
	}
	if !since.IsZero() {
		f.Since = since.UTC().Format(time.RFC3339Nano)
	}
	if !until.IsZero() {
		f.Until = until.UTC().Format(time.RFC3339Nano)
	}
	return nil
}

// LastSession is the most recently active session other than skip (the
// caller's own), so "the last session" means the one before this one.
func (s *Store) LastSession(skip string) (string, error) {
	var id string
	err := s.db.QueryRow(`SELECT session FROM entries WHERE session != '' AND session != ?
		ORDER BY ts DESC, id DESC LIMIT 1`, skip).Scan(&id)
	if err == sql.ErrNoRows {
		return "", errNoSession
	}
	return id, err
}

var errNoSession = errors.New("no earlier session in this journal")

type SessionInfo struct {
	ID        string `json:"id"`
	First     string `json:"first"`
	Last      string `json:"last"`
	LastTitle string `json:"last_title"`
	Entries   int    `json:"entries"`
}

func (s *Store) Sessions(f Filter, limit int) ([]SessionInfo, error) {
	w, args, err := f.where()
	if err != nil {
		return nil, err
	}
	rows, err := s.db.Query(`WITH matched AS (
			SELECT e.id, e.session, e.ts, e.title,
				row_number() OVER (PARTITION BY e.session ORDER BY e.ts DESC, e.id DESC) AS position
			FROM entries e WHERE e.session != '' AND `+w+`
		)
		SELECT session, min(ts), max(ts), count(*), max(CASE WHEN position = 1 THEN title END)
		FROM matched GROUP BY session ORDER BY max(ts) DESC, max(CASE WHEN position = 1 THEN id END) DESC LIMIT ?`, append(args, limit)...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []SessionInfo
	for rows.Next() {
		var si SessionInfo
		if err := rows.Scan(&si.ID, &si.First, &si.Last, &si.Entries, &si.LastTitle); err != nil {
			return nil, err
		}
		out = append(out, si)
	}
	return out, rows.Err()
}

type Count struct {
	Key string `json:"key"`
	N   int    `json:"count"`
}

// tagCounts lists every tag in the journal, most used first.
func tagCounts(q rowQuerier) ([]Count, error) {
	rows, err := q.Query(`SELECT tag, count(*) FROM tags GROUP BY 1 ORDER BY 2 DESC, 1 ASC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Count
	for rows.Next() {
		var c Count
		if err := rows.Scan(&c.Key, &c.N); err != nil {
			return nil, err
		}
		out = append(out, c)
	}
	return out, rows.Err()
}

// Stats counts matching entries by kind, tag and author.
func (s *Store) Stats(f Filter) (total int, first, last string, by map[string][]Count, err error) {
	w, args, err := f.where()
	if err != nil {
		return
	}
	var fp, lp sql.NullString
	if err = s.db.QueryRow(`SELECT count(*), min(e.ts), max(e.ts) FROM entries e WHERE `+w, args...).Scan(&total, &fp, &lp); err != nil {
		return
	}
	first, last = fp.String, lp.String
	by = map[string][]Count{"tag": {}, "kind": {}, "author": {}}
	tagQ := `SELECT t.tag, count(*) FROM entries e JOIN tags t ON t.entry_id = e.id WHERE ` + w + ` GROUP BY 1 ORDER BY 2 DESC, 1`
	tagArgs := args
	if w == "1=1" {
		// Cover directly from tags_tag without joining 20k+ entries.
		tagQ, tagArgs = `SELECT tag, count(*) FROM tags GROUP BY 1 ORDER BY 2 DESC, 1`, nil
	}
	for _, spec := range []struct {
		name, q string
		args    []any
	}{
		{"kind", `SELECT e.kind, count(*) FROM entries e WHERE ` + w + ` GROUP BY 1 ORDER BY 2 DESC, 1`, args},
		{"tag", tagQ, tagArgs},
		{"author", `SELECT e.author, count(*) FROM entries e WHERE ` + w + ` GROUP BY 1 ORDER BY 2 DESC, 1`, args},
	} {
		rows, qerr := s.db.Query(spec.q, spec.args...)
		if qerr != nil {
			return 0, "", "", nil, qerr
		}
		for rows.Next() {
			var c Count
			if err := rows.Scan(&c.Key, &c.N); err != nil {
				rows.Close()
				return 0, "", "", nil, err
			}
			by[spec.name] = append(by[spec.name], c)
		}
		if err := rows.Err(); err != nil {
			rows.Close()
			return 0, "", "", nil, err
		}
		rows.Close()
	}
	return
}

// List returns matching entries newest first, or oldest first.
func (s *Store) List(f Filter, limit int, oldest bool) ([]Entry, error) {
	w, args, err := f.where()
	if err != nil {
		return nil, err
	}
	order := "DESC"
	if oldest {
		order = "ASC"
	}
	rows, err := s.db.Query(`SELECT e.id FROM entries e WHERE `+w+` ORDER BY e.ts `+order+`, e.id `+order+` LIMIT ?`, append(args, limit)...)
	if err != nil {
		return nil, err
	}
	ids, err := scanIDs(rows)
	if err != nil {
		return nil, err
	}
	return s.getMany(ids)
}

func scanIDs(rows *sql.Rows) ([]string, error) {
	defer rows.Close()
	var ids []string
	for rows.Next() {
		var id string
		if err := rows.Scan(&id); err != nil {
			return nil, err
		}
		ids = append(ids, id)
	}
	return ids, rows.Err()
}

type pendingEntry struct {
	id, title, body string
}

// Pending returns entries (or the single entryID) with no vector from embedder.
func (s *Store) Pending(entryID, embedder string) ([]pendingEntry, error) {
	q := `SELECT e.id, e.title, e.body FROM entries e
		WHERE NOT EXISTS (SELECT 1 FROM vectors v WHERE v.entry_id = e.id AND v.embedder = ?)`
	args := []any{embedder}
	if entryID != "" {
		q, args = q+` AND e.id = ?`, append(args, entryID)
	}
	rows, err := s.db.Query(q+` ORDER BY e.rowid`, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []pendingEntry
	for rows.Next() {
		var p pendingEntry
		if err := rows.Scan(&p.id, &p.title, &p.body); err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	return out, rows.Err()
}

// Waiting counts entries with no vector from embedder yet.
func (s *Store) Waiting(embedder string) (int, error) {
	var n int
	err := s.db.QueryRow(`SELECT COUNT(*) FROM entries e
		WHERE NOT EXISTS (SELECT 1 FROM vectors v WHERE v.entry_id = e.id AND v.embedder = ?)`, embedder).Scan(&n)
	return n, err
}

// Unused counts vectors from embedders other than keep (older model revisions).
func (s *Store) Unused(keep ...string) ([]Count, error) {
	rows, err := s.db.Query(`SELECT embedder, count(*) FROM vectors GROUP BY embedder ORDER BY embedder`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Count
	for rows.Next() {
		var c Count
		if err := rows.Scan(&c.Key, &c.N); err != nil {
			return nil, err
		}
		if !slices.Contains(keep, c.Key) {
			out = append(out, c)
		}
	}
	return out, rows.Err()
}

// Prune deletes the vectors Unused counts.
func (s *Store) Prune(keep ...string) error {
	unused, err := s.Unused(keep...)
	if err != nil {
		return err
	}
	for _, u := range unused {
		if _, err := s.db.Exec(`DELETE FROM vectors WHERE embedder = ?`, u.Key); err != nil {
			return err
		}
	}
	return nil
}

func (s *Store) SetVec(entryID string, v []float32, embedder string) error {
	_, err := s.db.Exec(`INSERT INTO vectors (entry_id, embedder, vec) VALUES (?,?,?)
		ON CONFLICT (entry_id, embedder) DO UPDATE SET vec = excluded.vec`, entryID, embedder, encodeVec(v))
	return err
}

func retryBusy(fn func() error) error {
	err := fn()
	for i := 0; err != nil && strings.Contains(err.Error(), "SQLITE_BUSY") && i < 100; i++ {
		time.Sleep(time.Duration(10+mrand.IntN(20)) * time.Millisecond)
		err = fn()
	}
	return err
}

func (s *Store) Backup() (string, error) {
	return backupConn(s.db, s.dir, "journal")
}

func backupConn(db *sql.DB, dir, prefix string) (string, error) {
	bdir := filepath.Join(dir, "backups")
	if err := os.MkdirAll(bdir, 0o755); err != nil {
		return "", err
	}
	ts := time.Now().UTC().Format("20060102T150405Z")
	tmp, err := snapshot(db, bdir, prefix+"-"+ts+"-*")
	if err != nil {
		return "", err
	}
	// ListBackups only discovers .db files. Publish the finished copy
	// in one rename so readers never choose an in-progress snapshot.
	dst := tmp + ".db"
	if err := os.Rename(tmp, dst); err != nil {
		os.Remove(tmp)
		return "", err
	}
	return dst, nil
}

// VACUUM INTO accepts an empty file. Reserve it atomically so simultaneous
// backups cannot select the same name, even in the same clock tick.
func snapshot(db *sql.DB, dir, pattern string) (string, error) {
	f, err := os.CreateTemp(dir, pattern)
	if err != nil {
		return "", err
	}
	path := f.Name()
	if err := f.Close(); err != nil {
		os.Remove(path)
		return "", err
	}
	if _, err := db.Exec(`VACUUM INTO ?`, path); err != nil {
		os.Remove(path)
		return "", err
	}
	return path, nil
}

// BackupAll backs up every journal database under journalHome without invoking
// Open(), so databases on older schema versions are preserved untouched.
func BackupAll() ([]string, error) {
	home := journalHome()
	entries, err := os.ReadDir(home)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var paths []string
	var errs []error
	for _, ent := range entries {
		if !ent.IsDir() || strings.HasPrefix(ent.Name(), ".") {
			continue
		}
		dir := filepath.Join(home, ent.Name())
		dbPath := filepath.Join(dir, "journal.db")
		if _, err := os.Stat(dbPath); err != nil {
			continue
		}
		s, err := openLive(dir, "?_pragma=busy_timeout(15000)")
		if err != nil {
			errs = append(errs, fmt.Errorf("%s: %w", ent.Name(), err))
			continue
		}
		dst, berr := s.Backup()
		cerr := s.Close()
		if berr != nil {
			errs = append(errs, fmt.Errorf("%s: %w", ent.Name(), berr))
			continue
		}
		if cerr != nil {
			errs = append(errs, fmt.Errorf("%s: %w", ent.Name(), cerr))
			continue
		}
		paths = append(paths, dst)
	}
	return paths, errors.Join(errs...)
}

type BackupInfo struct {
	Name    string
	Path    string
	Schema  int
	Size    int64
	ModTime time.Time
}

func validateBackupDB(dbPath string) (int, error) {
	db, err := sql.Open("sqlite", "file:"+dbPath+"?mode=ro&_pragma=busy_timeout(5000)")
	if err != nil {
		return 0, err
	}
	defer db.Close()
	var qc string
	if err := db.QueryRow(`PRAGMA quick_check`).Scan(&qc); err != nil {
		return 0, fmt.Errorf("quick_check: %w", err)
	}
	if qc != "ok" {
		return 0, fmt.Errorf("quick_check failed: %s", qc)
	}
	var ver int
	if err := db.QueryRow(`PRAGMA user_version`).Scan(&ver); err != nil {
		return 0, fmt.Errorf("user_version: %w", err)
	}
	if ver <= 0 {
		return 0, fmt.Errorf("invalid schema version %d", ver)
	}
	if ver > schemaVersion {
		return ver, nil // preserve the version so restore can explain the mismatch
	}
	// A healthy SQLite file is not necessarily a usable journal. Check
	// the fields needed by the reader or by the relevant migration.
	checks := []string{
		`SELECT id,ts,project,session,author,kind,branch,commit_sha,title,body FROM entries LIMIT 0`,
		`SELECT entry_id,tag FROM tags LIMIT 0`,
		`SELECT entry_id,path FROM files LIMIT 0`,
		`SELECT src,dst FROM links LIMIT 0`,
	}
	switch {
	case ver < 6:
		checks = append(checks, `SELECT entry_id,modality,vec FROM chunks LIMIT 0`)
	case ver == 6:
		checks = append(checks, `SELECT id,entry_id,modality FROM chunks LIMIT 0`, `SELECT chunk_id,embedder,vec FROM vectors LIMIT 0`)
	default:
		checks = append(checks, `SELECT status,closed_at,closed_by FROM entries LIMIT 0`,
			`SELECT type FROM links LIMIT 0`, `SELECT entry_id,embedder,vec FROM vectors LIMIT 0`)
		var counters int
		if err := db.QueryRow(`SELECT count(*) FROM meta WHERE k IN ('deleted_gen','links_gen') AND v IS NOT NULL`).Scan(&counters); err != nil || counters != 2 {
			return 0, errors.New("missing journal search metadata")
		}
	}
	for _, q := range checks {
		if _, err := db.Exec(q); err != nil {
			return 0, fmt.Errorf("invalid journal schema: %w", err)
		}
	}
	var orphan bool
	if err := db.QueryRow(`SELECT EXISTS(SELECT 1 FROM pragma_foreign_key_check)`).Scan(&orphan); err != nil {
		return 0, fmt.Errorf("checking journal references: %w", err)
	}
	if orphan {
		return 0, errors.New("backup contains orphaned records")
	}
	return ver, nil
}

// ListBackups returns valid-named backup databases for project, newest first,
// probing each schema version read-only without modifying it.
func ListBackups(project string) ([]BackupInfo, error) {
	bdir := filepath.Join(journalHome(), project, "backups")
	ents, err := os.ReadDir(bdir)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []BackupInfo
	for _, ent := range ents {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".db") {
			continue
		}
		info, err := ent.Info()
		if err != nil {
			continue
		}
		p := filepath.Join(bdir, ent.Name())
		ver, _ := validateBackupDB(p)
		out = append(out, BackupInfo{
			Name:    ent.Name(),
			Path:    p,
			Schema:  ver,
			Size:    info.Size(),
			ModTime: info.ModTime(),
		})
	}
	slices.SortFunc(out, func(a, b BackupInfo) int {
		if a.ModTime.After(b.ModTime) {
			return -1
		}
		if a.ModTime.Before(b.ModTime) {
			return 1
		}
		return strings.Compare(b.Name, a.Name)
	})
	return out, nil
}

// Restore replaces a project's live journal.db with a validated backup copy
// after saving a safety snapshot of the current database. It does not invoke
// Open(), so restoring an older-schema backup leaves its schema version intact.
func Restore(project, backupPath string) (safetyBackup string, schemaVer int, err error) {
	dir := filepath.Join(journalHome(), project)
	if backupPath == "" {
		list, err := ListBackups(project)
		if err != nil {
			return "", 0, err
		}
		if len(list) == 0 {
			return "", 0, fmt.Errorf("no backups found for %s", project)
		}
		backupPath = list[0].Path
	} else if _, statErr := os.Stat(backupPath); statErr != nil && !strings.ContainsRune(backupPath, filepath.Separator) && !strings.ContainsRune(backupPath, '/') {
		backupPath = filepath.Join(dir, "backups", backupPath)
	}

	st, err := os.Stat(backupPath)
	if err != nil {
		return "", 0, err
	}
	if st.IsDir() {
		return "", 0, fmt.Errorf("%s is a directory", backupPath)
	}
	schemaVer, err = validateBackupDB(backupPath)
	if err != nil {
		return "", 0, fmt.Errorf("invalid backup %s: %w", backupPath, err)
	}

	if schemaVer > schemaVersion {
		return "", 0, fmt.Errorf("backup requires a newer jrnl (schema %d, this jrnl knows %d)", schemaVer, schemaVersion)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", 0, err
	}
	sock := socketPath()
	if _, _, ok := runningServer(sock); ok {
		if err := quitServer(sock, filepath.Join(filepath.Dir(sock), "jrnl.lock")); err != nil {
			return "", 0, err
		}
	}
	lock, err := lockJournal(dir, syscall.LOCK_EX|syscall.LOCK_NB)
	if errors.Is(err, syscall.EWOULDBLOCK) {
		return "", 0, fmt.Errorf("journal %s is in use, retry restore when other commands finish", project)
	}
	if err != nil {
		return "", 0, err
	}
	defer lock.Close()

	livePath := filepath.Join(dir, "journal.db")
	if _, statErr := os.Stat(livePath); statErr == nil {
		curDB, err := sql.Open("sqlite", "file:"+livePath+"?_pragma=busy_timeout(15000)")
		if err != nil {
			return "", 0, fmt.Errorf("open live db for safety backup: %w", err)
		}
		safetyBackup, err = backupConn(curDB, dir, "pre-restore")
		err = errors.Join(err, curDB.Close())
		if err != nil {
			return "", 0, fmt.Errorf("safety backup failed, restore aborted: %w", err)
		}
	} else if !errors.Is(statErr, os.ErrNotExist) {
		return "", 0, statErr
	}

	if err := installSnapshot(backupPath, livePath, schemaVer); err != nil {
		return safetyBackup, 0, err
	}
	if _, err := validateBackupDB(livePath); err != nil {
		if safetyBackup == "" {
			return "", 0, fmt.Errorf("post-restore verification failed: %w", err)
		}
		if rbErr := installSnapshot(safetyBackup, livePath, 0); rbErr != nil {
			return safetyBackup, 0, fmt.Errorf("post-restore verification failed: %w; rollback from %s failed: %w", err, safetyBackup, rbErr)
		}
		return safetyBackup, 0, fmt.Errorf("post-restore verification failed (rolled back): %w", err)
	}
	return safetyBackup, schemaVer, nil
}

// Verify the exact file that will become live. The live database remains
// intact on every failure up to and including the atomic rename.
func installSnapshot(source, live string, expected int) error {
	db, err := sql.Open("sqlite", "file:"+source+"?mode=ro&_pragma=busy_timeout(15000)")
	if err != nil {
		return err
	}
	staged, err := snapshot(db, filepath.Dir(live), ".journal-restore-*")
	db.Close()
	if err != nil {
		return fmt.Errorf("stage restore db: %w", err)
	}
	defer os.Remove(staged)
	ver, err := validateBackupDB(staged)
	if err != nil {
		return fmt.Errorf("invalid staged journal: %w", err)
	}
	if ver > schemaVersion || expected != 0 && ver != expected {
		return fmt.Errorf("unexpected schema %d in staged journal", ver)
	}
	// Closing the last live connection checkpoints and removes SQLite's
	// sidecars. A remaining WAL may belong to an older, unlocked client.
	for _, suffix := range []string{"-wal", "-shm", "-journal"} {
		if _, err := os.Stat(live + suffix); err == nil {
			return fmt.Errorf("journal is in use: %s still exists", live+suffix)
		} else if !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	if err := os.Rename(staged, live); err != nil {
		return fmt.Errorf("swap live db: %w", err)
	}
	return nil
}

func encodeVec(v []float32) any {
	if v == nil {
		return nil
	}
	b := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
	}
	return b
}

func decodeVec(b []byte) []float32 {
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

// newID returns a ULID: 48-bit millisecond time + 80 random bits, Crockford
// base32. IDs sort by creation time.
func newID() string {
	const enc = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
	var b [16]byte
	ms := uint64(time.Now().UnixMilli())
	for i := 5; i >= 0; i-- {
		b[i] = byte(ms)
		ms >>= 8
	}
	rand.Read(b[6:])
	// 128 bits -> 26 base32 chars, taking 5 bits at a time from the top.
	out := make([]byte, 26)
	hi := binary.BigEndian.Uint64(b[:8])
	lo := binary.BigEndian.Uint64(b[8:])
	for i := 25; i >= 0; i-- {
		out[i] = enc[lo&31]
		lo = lo>>5 | hi<<59
		hi >>= 5
	}
	return string(out)
}
