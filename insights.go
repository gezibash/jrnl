package main

import (
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

const (
	defaultDecisionMinSim = 0.82
	defaultBugMinSim      = 0.78
	defaultEchoDecMinSim  = 0.78
	defaultEchoBugMinSim  = 0.76
	maxPairwiseItems      = 500
)

var insightSections = []string{"decisions", "bugs", "open", "echoes"}

type EntryRef struct {
	Project string `json:"project,omitempty"`
	ID      string `json:"id"`
	Date    string `json:"date"`
	Title   string `json:"title"`
}

type DecisionPair struct {
	Cosine float64  `json:"cosine"`
	Newer  EntryRef `json:"newer"`
	Older  EntryRef `json:"older"`
	Hint   string   `json:"hint"`
}

type BugTagStat struct {
	Tag         string  `json:"tag"`
	Sessions    int     `json:"sessions"`
	BugSessions int     `json:"bug_sessions"`
	BugShare    float64 `json:"bug_share"`
	Bugs        int     `json:"bugs"`
	Decisions   int     `json:"decisions"`
	Milestones  int     `json:"milestones"`
}

type BugFileStat struct {
	Path     string `json:"path"`
	Sessions int    `json:"sessions"`
	Bugs     int    `json:"bugs"`
}

type BugPair struct {
	Cosine float64  `json:"cosine"`
	A      EntryRef `json:"a"`
	B      EntryRef `json:"b"`
}

type StaleOpen struct {
	Project       string   `json:"project,omitempty"`
	ID            string   `json:"id"`
	Kind          string   `json:"kind"`
	Title         string   `json:"title"`
	TS            string   `json:"ts"`
	AgeDays       float64  `json:"age_days"`
	LaterSessions int      `json:"later_sessions"`
	Tags          []string `json:"tags,omitempty"`
}

type CloseSpeed struct {
	Closed             int     `json:"closed"`
	MedianHours        float64 `json:"median_hours"`
	P90Hours           float64 `json:"p90_hours"`
	MaxHours           float64 `json:"max_hours"`
	SlowestTag         string  `json:"slowest_tag,omitempty"`
	SlowestMedianHours float64 `json:"slowest_median_hours,omitempty"`
}

type ProjectInsights struct {
	Project             string         `json:"project"`
	Entries             int            `json:"entries"`
	Sessions            int            `json:"sessions"`
	Days                int            `json:"days"`
	ActiveDecisions     int            `json:"active_decisions"`
	SupersededDecisions int            `json:"superseded_decisions"`
	OpenEntries         int            `json:"open_entries"`
	StaleOpenCount      int            `json:"stale_open_count"`
	OverLimitEntries    int            `json:"over_limit_entries"`
	MissingVectors      int            `json:"missing_vectors"`
	UnlinkedDecisions   []DecisionPair `json:"unlinked_decisions,omitempty"`
	BugTags             []BugTagStat   `json:"bug_tags,omitempty"`
	EffortSinks         []BugTagStat   `json:"effort_sinks,omitempty"`
	BugFiles            []BugFileStat  `json:"bug_files,omitempty"`
	BugClusters         []BugPair      `json:"bug_clusters,omitempty"`
	StaleOpen           []StaleOpen    `json:"stale_open,omitempty"`
	CloseSpeed          *CloseSpeed    `json:"close_speed,omitempty"`
}

type ProjectSummary struct {
	Project             string `json:"project"`
	Entries             int    `json:"entries"`
	Sessions            int    `json:"sessions"`
	Days                int    `json:"days"`
	ActiveDecisions     int    `json:"active_decisions"`
	SupersededDecisions int    `json:"superseded_decisions"`
	UnlinkedDecisions   int    `json:"unlinked_decisions"`
	OpenEntries         int    `json:"open_entries"`
	StaleOpenCount      int    `json:"stale_open_count"`
	OverLimitEntries    int    `json:"over_limit_entries"`
	MissingVectors      int    `json:"missing_vectors"`
}

type CrossEcho struct {
	Cosine float64  `json:"cosine"`
	A      EntryRef `json:"a"`
	B      EntryRef `json:"b"`
}

type PortfolioInsights struct {
	Projects               []ProjectSummary `json:"projects"`
	TotalEntries           int              `json:"total_entries"`
	TotalOpen              int              `json:"total_open"`
	TotalStaleOpen         int              `json:"total_stale_open"`
	TotalOverLimit         int              `json:"total_over_limit"`
	TotalUnlinkedDecisions int              `json:"total_unlinked_decisions"`
	TotalMissingVectors    int              `json:"total_missing_vectors"`
	DecisionEchoes         []CrossEcho      `json:"decision_echoes,omitempty"`
	BugEchoes              []CrossEcho      `json:"bug_echoes,omitempty"`
	OpenBugs               []StaleOpen      `json:"open_bugs,omitempty"`
}

type insightsOpts struct {
	sections   map[string]bool
	decMinSim  float64
	bugMinSim  float64
	echoDecSim float64
	echoBugSim float64
	stale      time.Duration
	limit      int
	ref        time.Time
}

type rawEntry struct {
	id, ts, session, kind, title, body, status, closedAt string
	tags, files                                          []string
	vec                                                  []float32
}

type loadedJournal struct {
	project string
	entries []rawEntry // ordered oldest -> newest
	byID    map[string]int
	supBy   map[string]bool
	linked  map[[2]string]bool
}

func (c *cli) cmdInsights(args []string) error {
	fs, project := c.flags("insights")
	f, limit := filterFlags(fs)
	*limit = 5
	all := fs.Bool("all", false, "")
	var sections multi
	fs.Var(&sections, "section", "")
	minSim := fs.Float64("min-sim", -1, "")
	staleStr := fs.String("stale", "7d", "")
	if err := parseNoArgs(fs, args, limit); err != nil {
		return err
	}
	if *limit <= 0 {
		return fmt.Errorf("--limit must be positive, not %d", *limit)
	}
	staleDur, err := parseStaleDuration(*staleStr)
	if err != nil {
		return fmt.Errorf("--stale: %w", err)
	}
	secSet := map[string]bool{}
	if len(sections) == 0 {
		for _, s := range insightSections {
			secSet[s] = true
		}
	} else {
		for _, s := range sections {
			if !slices.Contains(insightSections, s) {
				return fmt.Errorf("--section is one of %s, not %q", strings.Join(insightSections, ", "), s)
			}
			secSet[s] = true
		}
	}
	opts := insightsOpts{
		sections:   secSet,
		decMinSim:  defaultDecisionMinSim,
		bugMinSim:  defaultBugMinSim,
		echoDecSim: defaultEchoDecMinSim,
		echoBugSim: defaultEchoBugMinSim,
		stale:      staleDur,
		limit:      *limit,
		ref:        now(),
	}
	if flagSet(fs, "min-sim") {
		if math.IsNaN(*minSim) || *minSim <= 0 || *minSim > 1 {
			return fmt.Errorf("--min-sim must be in (0, 1], not %g", *minSim)
		}
		opts.decMinSim = *minSim
		opts.bugMinSim = *minSim
		opts.echoDecSim = *minSim
		opts.echoBugSim = *minSim
	}

	if *all {
		rep, err := buildPortfolioInsights(opts, *f)
		if err != nil {
			return err
		}
		if c.json {
			return writeJSON(os.Stdout, rep)
		}
		printPortfolioInsights(os.Stdout, rep, opts)
		return nil
	}

	s, g, err := open(*project, false)
	if err != nil {
		return err
	}
	defer s.Close()
	if err := f.resolve(s, currentSession(), false); err != nil {
		return err
	}
	j, err := loadJournalFromDB(g.project, s.db, f)
	if err != nil {
		return err
	}
	rep := analyzeProject(j, opts)
	if c.json {
		return writeJSON(os.Stdout, rep)
	}
	printProjectInsights(os.Stdout, rep, opts)
	return nil
}

func parseStaleDuration(s string) (time.Duration, error) {
	s = strings.ToLower(strings.TrimSpace(s))
	m := reDur.FindStringSubmatch(s)
	if m == nil {
		return 0, fmt.Errorf("use a duration like 24h, 7d or 2w, not %q", s)
	}
	n, err := strconv.Atoi(m[1])
	if err != nil || n < 0 {
		return 0, fmt.Errorf("invalid duration %q", s)
	}
	unit := map[string]time.Duration{
		"min": time.Minute,
		"m":   time.Minute,
		"h":   time.Hour,
		"d":   24 * time.Hour,
		"w":   7 * 24 * time.Hour,
	}[m[2]]
	return time.Duration(n) * unit, nil
}

func loadJournalFromDB(project string, db *sql.DB, f *Filter) (*loadedJournal, error) {
	w := "1=1"
	var args []any
	if f != nil {
		var err error
		w, args, err = f.where()
		if err != nil {
			return nil, err
		}
	}
	rows, err := db.Query(`SELECT e.id, e.ts, e.session, e.kind, e.title, e.body, e.status, e.closed_at
		FROM entries e WHERE `+w+` ORDER BY e.ts ASC, e.id ASC`, args...)
	if err != nil {
		return nil, err
	}
	j := &loadedJournal{
		project: project,
		byID:    map[string]int{},
		supBy:   map[string]bool{},
		linked:  map[[2]string]bool{},
	}
	for rows.Next() {
		var e rawEntry
		if err := rows.Scan(&e.id, &e.ts, &e.session, &e.kind, &e.title, &e.body, &e.status, &e.closedAt); err != nil {
			rows.Close()
			return nil, err
		}
		j.byID[e.id] = len(j.entries)
		j.entries = append(j.entries, e)
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return nil, err
	}
	rows.Close()
	if len(j.entries) == 0 {
		return j, nil
	}

	trows, err := db.Query(`SELECT entry_id, tag FROM tags ORDER BY entry_id, tag`)
	if err != nil {
		return nil, err
	}
	for trows.Next() {
		var id, tag string
		if err := trows.Scan(&id, &tag); err != nil {
			trows.Close()
			return nil, err
		}
		if idx, ok := j.byID[id]; ok {
			j.entries[idx].tags = append(j.entries[idx].tags, tag)
		}
	}
	trows.Close()

	frows, err := db.Query(`SELECT entry_id, path FROM files ORDER BY entry_id, path`)
	if err != nil {
		return nil, err
	}
	for frows.Next() {
		var id, path string
		if err := frows.Scan(&id, &path); err != nil {
			frows.Close()
			return nil, err
		}
		if idx, ok := j.byID[id]; ok {
			j.entries[idx].files = append(j.entries[idx].files, path)
		}
	}
	frows.Close()

	lrows, err := db.Query(`SELECT src, dst, type FROM links`)
	if err != nil {
		return nil, err
	}
	for lrows.Next() {
		var src, dst, typ string
		if err := lrows.Scan(&src, &dst, &typ); err != nil {
			lrows.Close()
			return nil, err
		}
		if typ == "supersedes" {
			j.supBy[dst] = true
		}
		j.linked[[2]string{src, dst}] = true
		j.linked[[2]string{dst, src}] = true
	}
	lrows.Close()

	vrows, err := db.Query(`SELECT entry_id, vec FROM vectors WHERE embedder = ?`, localID)
	if err == nil {
		for vrows.Next() {
			var id string
			var blob []byte
			if err := vrows.Scan(&id, &blob); err != nil {
				break
			}
			idx, ok := j.byID[id]
			if !ok {
				continue
			}
			v := decodeVec(blob)
			if len(v) > 0 {
				j.entries[idx].vec = normalize(v)
			}
		}
		vrows.Close()
	}
	return j, nil
}

func analyzeProject(j *loadedJournal, opts insightsOpts) ProjectInsights {
	rep := ProjectInsights{
		Project: j.project,
		Entries: len(j.entries),
	}
	if len(j.entries) == 0 {
		return rep
	}

	sessions := map[string]bool{}
	days := map[string]bool{}
	sessionLast := map[string]string{}
	var activeDecIdx, bugIdx []int
	var closedHours []float64
	closedByTag := map[string][]float64{}

	tagSessAll := map[string]map[string]bool{}
	tagSessBug := map[string]map[string]bool{}
	tagSessDec := map[string]map[string]bool{}
	tagSessMil := map[string]map[string]bool{}
	tagBugRaw := map[string]int{}
	fileBugSess := map[string]map[string]bool{}
	fileBugRaw := map[string]int{}

	addSess := func(m map[string]map[string]bool, k, sess string) {
		if m[k] == nil {
			m[k] = map[string]bool{}
		}
		m[k][sess] = true
	}

	for i := range j.entries {
		e := &j.entries[i]
		day := datePrefix(e.ts)
		days[day] = true
		if e.session != "" {
			sessions[e.session] = true
			if e.ts > sessionLast[e.session] {
				sessionLast[e.session] = e.ts
			}
		}
		if e.vec == nil {
			rep.MissingVectors++
		}
		if utf8.RuneCountInString(e.body) > maxEntryRunes {
			rep.OverLimitEntries++
		}
		if e.kind == "decision" {
			if j.supBy[e.id] {
				rep.SupersededDecisions++
			} else {
				rep.ActiveDecisions++
				if e.vec != nil {
					activeDecIdx = append(activeDecIdx, i)
				}
			}
		}
		if e.kind == "bug" && e.vec != nil {
			bugIdx = append(bugIdx, i)
		}
		if e.status == "open" {
			rep.OpenEntries++
		}
		if e.status == "closed" && e.closedAt != "" {
			if t0, err1 := time.Parse(time.RFC3339, e.ts); err1 == nil {
				if t1, err2 := time.Parse(time.RFC3339, e.closedAt); err2 == nil && !t1.Before(t0) {
					h := t1.Sub(t0).Hours()
					closedHours = append(closedHours, h)
					for _, t := range e.tags {
						closedByTag[t] = append(closedByTag[t], h)
					}
				}
			}
		}

		sessKey := e.session
		if sessKey == "" {
			sessKey = "day:" + day
		}
		for _, t := range e.tags {
			addSess(tagSessAll, t, sessKey)
			switch e.kind {
			case "bug":
				addSess(tagSessBug, t, sessKey)
				tagBugRaw[t]++
			case "decision":
				addSess(tagSessDec, t, sessKey)
			case "milestone":
				addSess(tagSessMil, t, sessKey)
			}
		}
		if e.kind == "bug" {
			for _, p := range e.files {
				addSess(fileBugSess, p, sessKey)
				fileBugRaw[p]++
			}
		}
	}
	rep.Sessions = len(sessions)
	rep.Days = len(days)

	if opts.sections["decisions"] {
		rep.UnlinkedDecisions = findUnlinkedDecisions(j, activeDecIdx, opts.decMinSim, opts.limit)
	}

	if opts.sections["bugs"] {
		var bugTags, sinks []BugTagStat
		for t, allS := range tagSessAll {
			st := BugTagStat{
				Tag:         t,
				Sessions:    len(allS),
				BugSessions: len(tagSessBug[t]),
				BugShare:    round3(float64(len(tagSessBug[t])) / float64(len(allS))),
				Bugs:        tagBugRaw[t],
				Decisions:   len(tagSessDec[t]),
				Milestones:  len(tagSessMil[t]),
			}
			if st.BugSessions >= 2 {
				bugTags = append(bugTags, st)
			}
			if st.Sessions >= 6 && st.Milestones <= 1 {
				sinks = append(sinks, st)
			}
		}
		slices.SortFunc(bugTags, func(a, b BugTagStat) int {
			if a.BugSessions != b.BugSessions {
				return b.BugSessions - a.BugSessions
			}
			if a.Bugs != b.Bugs {
				return b.Bugs - a.Bugs
			}
			return strings.Compare(a.Tag, b.Tag)
		})
		if len(bugTags) > opts.limit {
			bugTags = bugTags[:opts.limit]
		}
		rep.BugTags = bugTags

		slices.SortFunc(sinks, func(a, b BugTagStat) int {
			if a.Sessions != b.Sessions {
				return b.Sessions - a.Sessions
			}
			return strings.Compare(a.Tag, b.Tag)
		})
		if len(sinks) > opts.limit {
			sinks = sinks[:opts.limit]
		}
		rep.EffortSinks = sinks

		var bugFiles []BugFileStat
		for p, ss := range fileBugSess {
			if len(ss) >= 2 {
				bugFiles = append(bugFiles, BugFileStat{Path: p, Sessions: len(ss), Bugs: fileBugRaw[p]})
			}
		}
		slices.SortFunc(bugFiles, func(a, b BugFileStat) int {
			if a.Sessions != b.Sessions {
				return b.Sessions - a.Sessions
			}
			if a.Bugs != b.Bugs {
				return b.Bugs - a.Bugs
			}
			return strings.Compare(a.Path, b.Path)
		})
		if len(bugFiles) > opts.limit {
			bugFiles = bugFiles[:opts.limit]
		}
		rep.BugFiles = bugFiles
		rep.BugClusters = findBugClusters(j, bugIdx, opts.bugMinSim, opts.limit)
	}

	if opts.sections["open"] {
		var stale []StaleOpen
		for i := range j.entries {
			e := &j.entries[i]
			if e.status != "open" {
				continue
			}
			t0, err := time.Parse(time.RFC3339, e.ts)
			if err != nil {
				continue
			}
			age := opts.ref.Sub(t0)
			if age < opts.stale {
				continue
			}
			later := 0
			for s, last := range sessionLast {
				if s != e.session && last > e.ts {
					later++
				}
			}
			stale = append(stale, StaleOpen{
				ID:            e.id,
				Kind:          e.kind,
				Title:         e.title,
				TS:            e.ts,
				AgeDays:       round1(age.Hours() / 24),
				LaterSessions: later,
				Tags:          e.tags,
			})
		}
		rep.StaleOpenCount = len(stale)
		if len(stale) > opts.limit {
			stale = stale[:opts.limit]
		}
		rep.StaleOpen = stale

		if len(closedHours) > 0 {
			slices.Sort(closedHours)
			cs := &CloseSpeed{
				Closed:      len(closedHours),
				MedianHours: round1(closedHours[len(closedHours)/2]),
				P90Hours:    round1(closedHours[min(len(closedHours)-1, int(float64(len(closedHours))*0.9))]),
				MaxHours:    round1(closedHours[len(closedHours)-1]),
			}
			for t, hs := range closedByTag {
				if len(hs) < 3 {
					continue
				}
				slices.Sort(hs)
				med := round1(hs[len(hs)/2])
				if med > cs.SlowestMedianHours {
					cs.SlowestTag = t
					cs.SlowestMedianHours = med
				}
			}
			rep.CloseSpeed = cs
		}
	}
	return rep
}

func findUnlinkedDecisions(j *loadedJournal, idxs []int, minSim float64, limit int) []DecisionPair {
	if len(idxs) > maxPairwiseItems {
		idxs = idxs[len(idxs)-maxPairwiseItems:]
	}
	var pairs []DecisionPair
	for a := 0; a < len(idxs); a++ {
		ea := &j.entries[idxs[a]]
		for b := a + 1; b < len(idxs); b++ {
			eb := &j.entries[idxs[b]]
			if len(ea.vec) != len(eb.vec) || j.linked[[2]string{ea.id, eb.id}] {
				continue
			}
			sim := float64(dot(ea.vec, eb.vec))
			if sim < minSim {
				continue
			}
			// entries are ordered oldest -> newest, so eb is newer than ea.
			newer, older := eb, ea
			pairs = append(pairs, DecisionPair{
				Cosine: round3(sim),
				Newer:  EntryRef{ID: newer.id, Date: datePrefix(newer.ts), Title: newer.title},
				Older:  EntryRef{ID: older.id, Date: datePrefix(older.ts), Title: older.title},
				Hint:   fmt.Sprintf("jrnl link %s %s --supersedes", shortID(newer.id), shortID(older.id)),
			})
		}
	}
	slices.SortFunc(pairs, func(a, b DecisionPair) int {
		if a.Cosine > b.Cosine {
			return -1
		}
		if a.Cosine < b.Cosine {
			return 1
		}
		return strings.Compare(b.Newer.ID, a.Newer.ID)
	})
	if limit > 0 && len(pairs) > limit {
		pairs = pairs[:limit]
	}
	return pairs
}

func findBugClusters(j *loadedJournal, idxs []int, minSim float64, limit int) []BugPair {
	if len(idxs) > maxPairwiseItems {
		idxs = idxs[len(idxs)-maxPairwiseItems:]
	}
	var pairs []BugPair
	for a := 0; a < len(idxs); a++ {
		ea := &j.entries[idxs[a]]
		for b := a + 1; b < len(idxs); b++ {
			eb := &j.entries[idxs[b]]
			if len(ea.vec) != len(eb.vec) || j.linked[[2]string{ea.id, eb.id}] {
				continue
			}
			if ea.session != "" && ea.session == eb.session {
				continue
			}
			if ea.session == "" && eb.session == "" && datePrefix(ea.ts) == datePrefix(eb.ts) {
				continue
			}
			sim := float64(dot(ea.vec, eb.vec))
			if sim < minSim {
				continue
			}
			pairs = append(pairs, BugPair{
				Cosine: round3(sim),
				A:      EntryRef{ID: ea.id, Date: datePrefix(ea.ts), Title: ea.title},
				B:      EntryRef{ID: eb.id, Date: datePrefix(eb.ts), Title: eb.title},
			})
		}
	}
	slices.SortFunc(pairs, func(a, b BugPair) int {
		if a.Cosine > b.Cosine {
			return -1
		}
		if a.Cosine < b.Cosine {
			return 1
		}
		return strings.Compare(b.B.ID, a.B.ID)
	})
	if limit > 0 && len(pairs) > limit {
		pairs = pairs[:limit]
	}
	return pairs
}

func buildPortfolioInsights(opts insightsOpts, filter Filter) (PortfolioInsights, error) {
	if _, _, err := filter.where(); err != nil {
		return PortfolioInsights{}, err
	}
	home := journalHome()
	ents, err := os.ReadDir(home)
	if errors.Is(err, os.ErrNotExist) {
		return PortfolioInsights{Projects: []ProjectSummary{}}, nil
	}
	if err != nil {
		return PortfolioInsights{}, err
	}

	type crossItem struct {
		project string
		entry   rawEntry
	}
	var allDecs, allBugs []crossItem
	var openBugs []StaleOpen
	rep := PortfolioInsights{Projects: []ProjectSummary{}}

	for _, ent := range ents {
		name := ent.Name()
		if !ent.IsDir() || strings.HasPrefix(name, ".") || strings.HasSuffix(name, ".empty-bak") {
			continue
		}
		dbPath := filepath.Join(home, name, "journal.db")
		if _, err := os.Stat(dbPath); err != nil {
			continue
		}
		s, err := openLive(filepath.Dir(dbPath), "?mode=ro&_pragma=busy_timeout(5000)")
		if err != nil {
			continue
		}
		var ver int
		if err := s.db.QueryRow(`PRAGMA user_version`).Scan(&ver); err != nil || ver < 5 {
			s.Close()
			continue
		}
		f := filter
		if err := f.resolve(s, currentSession(), true); err != nil {
			s.Close()
			if errors.Is(err, errNoSession) {
				continue
			}
			return PortfolioInsights{}, fmt.Errorf("%s: %w", name, err)
		}
		j, lerr := loadJournalFromDB(name, s.db, &f)
		s.Close()
		if lerr != nil || len(j.entries) == 0 {
			continue
		}

		// Count full unlinked decisions (limit 0 = all) for accurate summary totals.
		pOpts := opts
		pOpts.sections = map[string]bool{"decisions": true, "open": true}
		pOpts.limit = 0
		pi := analyzeProject(j, pOpts)

		summary := ProjectSummary{
			Project:             name,
			Entries:             pi.Entries,
			Sessions:            pi.Sessions,
			Days:                pi.Days,
			ActiveDecisions:     pi.ActiveDecisions,
			SupersededDecisions: pi.SupersededDecisions,
			UnlinkedDecisions:   len(pi.UnlinkedDecisions),
			OpenEntries:         pi.OpenEntries,
			StaleOpenCount:      pi.StaleOpenCount,
			OverLimitEntries:    pi.OverLimitEntries,
			MissingVectors:      pi.MissingVectors,
		}
		rep.Projects = append(rep.Projects, summary)
		rep.TotalEntries += summary.Entries
		rep.TotalOpen += summary.OpenEntries
		rep.TotalStaleOpen += summary.StaleOpenCount
		rep.TotalOverLimit += summary.OverLimitEntries
		rep.TotalUnlinkedDecisions += summary.UnlinkedDecisions
		rep.TotalMissingVectors += summary.MissingVectors

		for i := range j.entries {
			e := j.entries[i]
			if e.kind == "decision" && !j.supBy[e.id] && e.vec != nil {
				allDecs = append(allDecs, crossItem{name, e})
			}
			if e.kind == "bug" {
				if e.vec != nil {
					allBugs = append(allBugs, crossItem{name, e})
				}
				if e.status == "open" {
					ageDays := 0.0
					if t0, err := time.Parse(time.RFC3339, e.ts); err == nil {
						ageDays = round1(opts.ref.Sub(t0).Hours() / 24)
					}
					openBugs = append(openBugs, StaleOpen{
						Project: name,
						ID:      e.id,
						Kind:    e.kind,
						Title:   e.title,
						TS:      e.ts,
						AgeDays: ageDays,
						Tags:    e.tags,
					})
				}
			}
		}
	}

	slices.SortFunc(rep.Projects, func(a, b ProjectSummary) int {
		if a.Entries != b.Entries {
			return b.Entries - a.Entries
		}
		return strings.Compare(a.Project, b.Project)
	})

	if opts.sections["echoes"] {
		findEchoes := func(items []crossItem, minSim float64) []CrossEcho {
			if len(items) > maxPairwiseItems {
				slices.SortFunc(items, func(a, b crossItem) int { return strings.Compare(a.entry.ts, b.entry.ts) })
				items = items[len(items)-maxPairwiseItems:]
			}
			var out []CrossEcho
			for i := 0; i < len(items); i++ {
				a := items[i]
				for j := i + 1; j < len(items); j++ {
					b := items[j]
					if a.project == b.project || len(a.entry.vec) != len(b.entry.vec) {
						continue
					}
					sim := float64(dot(a.entry.vec, b.entry.vec))
					if sim < minSim {
						continue
					}
					out = append(out, CrossEcho{
						Cosine: round3(sim),
						A:      EntryRef{Project: a.project, ID: a.entry.id, Date: datePrefix(a.entry.ts), Title: a.entry.title},
						B:      EntryRef{Project: b.project, ID: b.entry.id, Date: datePrefix(b.entry.ts), Title: b.entry.title},
					})
				}
			}
			slices.SortFunc(out, func(a, b CrossEcho) int {
				if a.Cosine > b.Cosine {
					return -1
				}
				if a.Cosine < b.Cosine {
					return 1
				}
				return strings.Compare(a.A.ID, b.A.ID)
			})
			if len(out) > opts.limit {
				out = out[:opts.limit]
			}
			return out
		}
		rep.DecisionEchoes = findEchoes(allDecs, opts.echoDecSim)
		rep.BugEchoes = findEchoes(allBugs, opts.echoBugSim)
	}

	if opts.sections["open"] && len(openBugs) > 0 {
		slices.SortFunc(openBugs, func(a, b StaleOpen) int {
			return strings.Compare(a.TS, b.TS)
		})
		if len(openBugs) > opts.limit {
			openBugs = openBugs[:opts.limit]
		}
		rep.OpenBugs = openBugs
	}
	return rep, nil
}

func printProjectInsights(w io.Writer, rep ProjectInsights, opts insightsOpts) {
	fmt.Fprintf(w, "%s: %d entries, %d sessions, %d days (%d active decisions, %d superseded, %d open)\n",
		rep.Project, rep.Entries, rep.Sessions, rep.Days, rep.ActiveDecisions, rep.SupersededDecisions, rep.OpenEntries)
	if rep.MissingVectors > 0 {
		fmt.Fprintf(w, "note: %d entry(ies) have no embedding yet (run `jrnl reindex` for semantic checks)\n", rep.MissingVectors)
	}
	shown := false

	if len(rep.UnlinkedDecisions) > 0 {
		shown = true
		fmt.Fprintf(w, "\nunlinked active decisions (cos >= %.2f):\n", opts.decMinSim)
		for _, p := range rep.UnlinkedDecisions {
			fmt.Fprintf(w, "  %.3f  %s %s  <->  %s %s\n         %s\n",
				p.Cosine, p.Newer.Date, truncate(p.Newer.Title, 46), p.Older.Date, truncate(p.Older.Title, 46), p.Hint)
		}
	}
	if len(rep.BugTags) > 0 {
		shown = true
		fmt.Fprintln(w, "\nbug magnets by tag (distinct sessions):")
		for _, t := range rep.BugTags {
			fmt.Fprintf(w, "  #%-14s %2d/%-2d sessions (%2.0f%%)  %d bugs, %d milestones\n",
				t.Tag, t.BugSessions, t.Sessions, t.BugShare*100, t.Bugs, t.Milestones)
		}
	}
	if len(rep.EffortSinks) > 0 {
		shown = true
		fmt.Fprintln(w, "\nhigh effort, few milestones:")
		for _, t := range rep.EffortSinks {
			fmt.Fprintf(w, "  #%-14s %2d sessions, %d decisions, %d milestones\n",
				t.Tag, t.Sessions, t.Decisions, t.Milestones)
		}
	}
	if len(rep.BugFiles) > 0 {
		shown = true
		fmt.Fprintln(w, "\nbug magnets by file (distinct sessions):")
		for _, f := range rep.BugFiles {
			fmt.Fprintf(w, "  %2d sessions (%2d bugs)  %s\n", f.Sessions, f.Bugs, f.Path)
		}
	}
	if len(rep.BugClusters) > 0 {
		shown = true
		fmt.Fprintf(w, "\nrecurring cross-session bug pairs (cos >= %.2f):\n", opts.bugMinSim)
		for _, p := range rep.BugClusters {
			fmt.Fprintf(w, "  %.3f  %s %s  <->  %s %s\n",
				p.Cosine, p.A.Date, truncate(p.A.Title, 46), p.B.Date, truncate(p.B.Title, 46))
		}
	}
	if len(rep.StaleOpen) > 0 {
		shown = true
		fmt.Fprintf(w, "\nstale open work (%d total):\n", rep.StaleOpenCount)
		for _, o := range rep.StaleOpen {
			fmt.Fprintf(w, "  %s  %4.1fd  +%2d sess  %-9s %s\n", shortID(o.ID), o.AgeDays, o.LaterSessions, o.Kind, truncate(o.Title, 64))
		}
	}
	if rep.CloseSpeed != nil {
		shown = true
		fmt.Fprintf(w, "\ntime to close (%d closed): median %.1fh, p90 %.1fh, max %.1fh",
			rep.CloseSpeed.Closed, rep.CloseSpeed.MedianHours, rep.CloseSpeed.P90Hours, rep.CloseSpeed.MaxHours)
		if rep.CloseSpeed.SlowestTag != "" {
			fmt.Fprintf(w, " (slowest: #%s %.1fh)", rep.CloseSpeed.SlowestTag, rep.CloseSpeed.SlowestMedianHours)
		}
		fmt.Fprintln(w)
	}
	if !shown {
		fmt.Fprintln(w, "no actionable findings")
	}
}

func printPortfolioInsights(w io.Writer, rep PortfolioInsights, opts insightsOpts) {
	if len(rep.Projects) == 0 {
		fmt.Fprintln(w, "no journals found")
		return
	}
	fmt.Fprintf(w, "portfolio: %d journals, %d entries, %d open (%d stale), %d unlinked decision pairs, %d >%d chars\n\n",
		len(rep.Projects), rep.TotalEntries, rep.TotalOpen, rep.TotalStaleOpen, rep.TotalUnlinkedDecisions, rep.TotalOverLimit, maxEntryRunes)
	fmt.Fprintf(w, "%-28s %5s %4s %4s %6s %5s %5s\n", "project", "n", "sess", "dec", "unlink", "open", ">1500")
	for _, p := range rep.Projects {
		fmt.Fprintf(w, "%-28s %5d %4d %4d %6d %5d %5d\n",
			truncate(p.Project, 28), p.Entries, p.Sessions, p.ActiveDecisions, p.UnlinkedDecisions, p.OpenEntries, p.OverLimitEntries)
	}
	if len(rep.DecisionEchoes) > 0 {
		fmt.Fprintf(w, "\ncross-project decision echoes (cos >= %.2f):\n", opts.echoDecSim)
		for _, e := range rep.DecisionEchoes {
			fmt.Fprintf(w, "  %.3f  [%s] %s  <->  [%s] %s\n",
				e.Cosine, e.A.Project, truncate(e.A.Title, 40), e.B.Project, truncate(e.B.Title, 40))
		}
	}
	if len(rep.BugEchoes) > 0 {
		fmt.Fprintf(w, "\ncross-project bug echoes (cos >= %.2f):\n", opts.echoBugSim)
		for _, e := range rep.BugEchoes {
			fmt.Fprintf(w, "  %.3f  [%s] %s  <->  [%s] %s\n",
				e.Cosine, e.A.Project, truncate(e.A.Title, 40), e.B.Project, truncate(e.B.Title, 40))
		}
	}
	if len(rep.OpenBugs) > 0 {
		fmt.Fprintf(w, "\nopen bugs across journals:\n")
		for _, o := range rep.OpenBugs {
			fmt.Fprintf(w, "  [%-24s] %s  %4.1fd  %s\n", truncate(o.Project, 24), shortID(o.ID), o.AgeDays, truncate(o.Title, 56))
		}
	}
}

func writeJSON(w io.Writer, v any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}

func datePrefix(ts string) string {
	if len(ts) >= 10 {
		return ts[:10]
	}
	return ts
}

func shortID(id string) string {
	if len(id) > 10 {
		return id[:10]
	}
	return id
}

func round1(f float64) float64 { return math.Round(f*10) / 10 }
func round3(f float64) float64 { return math.Round(f*1000) / 1000 }
