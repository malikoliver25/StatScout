"""RotoWire NBA daily lineups (free, no key, server-rendered HTML): expected starting-5 +
may-not-play list per game. One GET per run, 1h cached. Parsed with stdlib html.parser —
no new dependency.

Verified structure (2026-12-03): each game = div.lineup__box > div.lineup__teams with two
a.lineup__team (is-visit / is-home, team abbr in div.lineup__abbr), then ul.lineup__list per
side; expected starters are li.lineup__player under li.lineup__status.is-expected, with
div.lineup__pos + a[title=name]; may-not-play are li.lineup__player with is-pct-play-<0-75>
and span.lineup__inj carrying the status word (Out/Questionable/...)."""
import re
import urllib.request
from html.parser import HTMLParser

URL = "https://www.rotowire.com/basketball/nba-lineups.php"
_HDRS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"}


class _P(HTMLParser):
    def __init__(self):
        super().__init__()
        self.games = []
        self.g = None          # current game {away, home, starters: {team: [...]}, out: [...]}
        self.side = None       # 'away' | 'home' while inside a lineup__list
        self.cur = None        # current player li accumulator
        self.in_pos = self.in_a = self.in_inj = self.in_abbr = False
        self.buf = ""
        self.expected = False

    def handle_starttag(self, tag, attrs):
        cls = dict(attrs).get("class", "")
        if "lineup__box" in cls:
            if self.g and self.g["away"] and self.g["home"]:
                self.games.append(self.g)
            self.g = {"away": "", "home": "", "starters": {}, "out": []}
        elif self.g is not None and "lineup__team" in cls:
            self.side = "home" if "is-home" in cls else "away"
            self._pending_side = self.side
        elif self.g is not None and "lineup__abbr" in cls:
            self.in_abbr = True; self.buf = ""
            if self.side is None:
                self.side = getattr(self, "_pending_side", None)
        elif self.g is not None and "lineup__list" in cls:
            self.side = "home" if "is-home" in cls else "away"
        elif self.g is not None and "is-expected" in cls:
            self.expected = True
        elif self.g is not None and "lineup__title" in cls:
            self.expected = False  # any section title (EXPECTED LINEUP vs MAY NOT PLAY) resets; is-expected sets it back True
        elif self.g is not None and "lineup__player" in cls:
            self._cur_cls = cls
            self.cur = {"pos": "", "name": "", "inj": "", "title": dict(attrs).get("title", "")}
        elif self.cur is not None and "lineup__pos" in cls:
            self.in_pos = True; self.buf = ""
        elif tag == "a" and self.cur is not None:
            self._a_title = dict(attrs).get("title", "")  # full name ('Trae Young'); link text is abbreviated
            self.in_a = True; self.buf = ""
        elif self.cur is not None and "lineup__inj" in cls:
            self.in_inj = True; self.buf = ""

    def handle_data(self, d):
        if self.in_abbr or self.in_pos or self.in_a or self.in_inj:
            self.buf += d

    def handle_endtag(self, tag):
        if tag == "div" and self.in_abbr and self.g is not None:
            abbr = self.buf.strip()
            if abbr:
                if self.g["away"] == "" :
                    self.g["away"] = abbr
                elif self.g["home"] == "" and abbr != self.g["away"]:
                    self.g["home"] = abbr
            self.in_abbr = False
        if tag == "div" and self.in_pos and self.cur is not None:
            self.cur["pos"] = self.buf.strip(); self.in_pos = False
        if tag == "a" and self.in_a and self.cur is not None:
            self.cur["name"] = self._a_title or self.buf.strip(); self.in_a = False  # 2026-12-03: full name lives on the inner a[title] ('Trae Young'), link text is abbreviated ('T. Young')
        if tag == "span" and self.in_inj and self.cur is not None:
            self.cur["inj"] = self.buf.strip(); self.in_inj = False
        if tag == "li" and self.cur is not None and self.g is not None:
            if self.cur["name"]:
                pct = re.search(r"is-pct-play-(\d+)", self._cur_cls or "")
                pctv = int(pct.group(1)) if pct else 100
                if self.expected and self.side and pctv >= 100:
                    self.g["starters"].setdefault(self.g[self.side], []).append((self.cur["pos"], self.cur["name"]))
                else:
                    # 2026-12-09 (#6): keep play% on the may-not-play entry — a GTD at 25% is a
                    # graduated discount, not the binary out/doubtful shave the consumer applies.
                    _entry = (self.cur["name"], self.cur["inj"] or self.cur["title"], pctv)
                    if _entry not in self.g["out"]:
                        self.g["out"].append(_entry)
            self.cur = None
        if tag == "ul" and self.g is not None:
            self.expected = False
        if tag == "div" and self.g is not None and self.g.get("_open"):
            pass

    def close_game(self):
        if self.g and self.g["away"] and self.g["home"]:
            self.games.append(self.g)
        self.g = None; self.side = None; self.expected = False


def fetch_nba_lineups():
    """[{away, home, starters: {team_abbr: [(pos, name)]}, out: [(name, status)]}]. 1h cached. {} on failure."""
    ck = "rotowire_nba_lineups"
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, ck, 3600)
        if pv is not None:
            return pv
    except Exception:
        pass
    try:
        req = urllib.request.Request(URL, headers=_HDRS)
        html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "replace")
        p = _P()
        p.feed(html)
        p.close_game()
        # close any games still open (one per box; close_game also called at each new box via feed order)
        out = p.games
        if out:
            try:
                from .. import db as _dbmod
                _dbmod.cache_set(None, ck, out)
            except Exception:
                pass
        return out
    except Exception:
        return []


def expected_starters_map():
    """normalized player name -> {'starter': bool, 'status': str|None, 'game': 'A vs B'}.
    Starters bump counting-stat overs; out/questionable entries pair with the injury filter."""
    from ..engine.calibrate import _normalize_team
    out = {}
    for g in fetch_nba_lineups():
        label = f"{g['away']} vs {g['home']}"
        for team, plist in g["starters"].items():
            for pos, name in plist:
                out[_normalize_team(name)] = {"starter": True, "status": None, "game": label}
        for entry in g["out"]:
            name, status = entry[0], entry[1]
            play_pct = entry[2] if len(entry) > 2 else None
            out[_normalize_team(name)] = {"starter": False, "status": status, "play_pct": play_pct, "game": label}
    return out
