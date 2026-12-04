// Search in your own words: typo fixing, a slang list, then BM25 over the catalogue.
// The same steps as section 6 of analysis.ipynb.
const FIELD_WEIGHT = { name: 3, type: 3, colour: 2, details: 2, desc: 1 };

export const tokens = (text) => (text.toLowerCase().match(/[a-z0-9]+(?:-[a-z0-9]+)?/g) || []);

function trigrams(t) {
  t = `#${t}#`;
  const s = new Set();
  for (let i = 0; i < t.length - 2; i++) s.add(t.slice(i, i + 3));
  return s;
}

// optimal string alignment distance: insert, delete, substitute, or swap neighbours
function edits(a, b) {
  const d = Array.from({ length: a.length + 1 }, (_, i) => Array.from({ length: b.length + 1 }, (_, j) => (i * j === 0 ? i + j : 0)));
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] !== b[j - 1]));
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1);
    }
  }
  return d[a.length][b.length];
}

export class Search {
  constructor(items, slang, frameWords) {
    this.items = items;
    this.slang = slang;
    this.frameWords = frameWords;
    this.docs = items.map((r) => ({
      name: tokens(r.name),
      type: tokens(`${r.type} ${r.shape}`),
      colour: tokens([...new Set(r.variants.map((v) => v.colour))].join(" ")),
      desc: tokens(r.desc || ""),
      details: tokens(`${r.length}-length ${r.sleeve}-sleeved ${r.fit}`),
    }));
    this.df = new Map();
    for (const d of this.docs) {
      const seen = new Set(Object.values(d).flat());
      for (const t of seen) this.df.set(t, (this.df.get(t) || 0) + 1);
    }
    const n = this.docs.length;
    this.idf = new Map([...this.df].map(([t, k]) => [t, Math.log(1 + (n - k + 0.5) / (k + 0.5))]));
    this.avg = {};
    for (const f of Object.keys(FIELD_WEIGHT)) this.avg[f] = this.docs.reduce((s, d) => s + d[f].length, 0) / n;
    this.vocab = [...this.df.keys(), ...Object.keys(slang)].map((v) => [v, trigrams(v)]);
  }

  correct(word) {
    if (this.df.has(word) || word in this.slang || word in this.frameWords || word.length < 3) return word;
    const g = trigrams(word), limit = word.length <= 5 ? 1 : 2;
    let best = null, bestKey = [Infinity, 0];
    for (const [v, vg] of this.vocab) {
      let shared = false;
      for (const x of g) if (vg.has(x)) { shared = true; break; }
      if (!shared || Math.abs(v.length - word.length) > limit) continue;
      const key = [edits(word, v), -(this.df.get(v) || 0)];
      if (key[0] < bestKey[0] || (key[0] === bestKey[0] && key[1] < bestKey[1])) { best = v; bestKey = key; }
    }
    return best && bestKey[0] <= limit ? best : word;
  }

  // returns the words searched for (after fixes), so the page can show what it understood
  parse(query) {
    const words = [], shown = [];
    let frame = null;
    for (let t of tokens(query)) {
      t = this.correct(t);
      if (t in this.frameWords) { frame = this.frameWords[t]; continue; }
      shown.push(t);
      words.push(...(t in this.slang ? tokens(this.slang[t]) : [t]));
    }
    return { words, shown, frame };
  }

  scores(words) {
    const s = new Float32Array(this.docs.length);
    const uniq = [...new Set(words)].filter((t) => this.idf.has(t));
    this.docs.forEach((d, i) => {
      for (const t of uniq) {
        for (const [f, w] of Object.entries(FIELD_WEIGHT)) {
          let tf = 0;
          for (const x of d[f]) if (x === t) tf++;
          if (tf) s[i] += (w * this.idf.get(t) * tf * 2.2) / (tf + 1.2 * (0.25 + (0.75 * d[f].length) / this.avg[f]));
        }
      }
    });
    return s;
  }
}
