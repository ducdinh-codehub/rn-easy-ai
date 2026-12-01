// Vietnamese text normalization: expand numbers, times, dates, etc. into spoken words
// BEFORE phonemization (the syllable lexicon can't read digits). Rules/convention mirror
// sea_g2p's Rust Normalizer (validated against it in scripts/verify).

const DIGITS = [
  "không",
  "một",
  "hai",
  "ba",
  "bốn",
  "năm",
  "sáu",
  "bảy",
  "tám",
  "chín",
];

// Spoken Vietnamese names for isolated Latin letters (incl. foreign f/j/w/z). These are plain
// Vietnamese words, so the normal phonemizer reads them; a couple of multi-syllable names rely
// on the rules-based fallback, which is fine.
const LETTER_NAMES: Record<string, string> = {
  a: "a",
  b: "bê",
  c: "xê",
  d: "dê",
  e: "e",
  f: "ép",
  g: "giê",
  h: "hát",
  i: "i",
  j: "giê",
  k: "ca",
  l: "lờ",
  m: "mờ",
  n: "nờ",
  o: "o",
  p: "pê",
  q: "quy",
  r: "rờ",
  s: "ét",
  t: "tê",
  u: "u",
  v: "vê",
  w: "vê kép",
  x: "ích",
  y: "i",
  z: "dét",
};

function readTwo(n: number): string {
  if (n < 10) return DIGITS[n];
  const t = Math.floor(n / 10);
  const u = n % 10;
  if (t === 1) {
    if (u === 0) return "mười";
    return u === 5 ? "mười lăm" : `mười ${DIGITS[u]}`;
  }
  let s = `${DIGITS[t]} mươi`;
  if (u === 1) s += " mốt";
  else if (u === 5) s += " lăm";
  else if (u > 0) s += ` ${DIGITS[u]}`;
  return s;
}

function readThree(n: number, force: boolean): string {
  // n: 0..999. `force` => this is a lower group of a larger number: show "không trăm…".
  const h = Math.floor(n / 100);
  const r = n % 100;
  const parts: string[] = [];
  if (h > 0) {
    parts.push(DIGITS[h], "trăm");
    if (r > 0) parts.push(r < 10 ? `lẻ ${DIGITS[r]}` : readTwo(r));
  } else if (force) {
    parts.push("không", "trăm");
    if (r > 0) parts.push(r < 10 ? `lẻ ${DIGITS[r]}` : readTwo(r));
  } else if (r > 0) {
    parts.push(readTwo(r));
  }
  return parts.join(" ");
}

function readNumber(n: number): string {
  if (n === 0) return "không";
  const th = Math.floor(n / 1000);
  const u = n % 1000;
  const parts: string[] = [];
  if (th > 0) {
    parts.push(readThree(th, false), "nghìn");
    if (u > 0) parts.push(readThree(u, true));
  } else {
    parts.push(readThree(u, false));
  }
  return parts.join(" ").replace(/\s+/g, " ").trim();
}

/** Read a digit string as a cardinal (≤6 digits) or digit-by-digit (≥7, matching sea_g2p). */
function readNum(str: string): string {
  const digits = str.replace(/^0+(?=\d)/, "");
  if (digits.length >= 7)
    return digits
      .split("")
      .map((d) => DIGITS[+d])
      .join(" ");
  return readNumber(parseInt(digits, 10));
}

// Roman numerals. Only expanded after a context word (below), because "I/V/X/C/D/L/M" are also
// ordinary letters — a bare "V" or "C" must stay a letter, not become a number.
const ROMAN_VALUES: Record<string, number> = {
  I: 1,
  V: 5,
  X: 10,
  L: 50,
  C: 100,
  D: 500,
  M: 1000,
};
// Strict grammar so only well-formed numerals convert (rejects e.g. "IIV", "VX").
const ROMAN_RE = /^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$/;
// Words that precede a Roman numeral. STRONG contexts are unambiguously numeric, so even a single
// letter converts ("thế kỷ V" → 5). WEAK contexts (grades/sections) commonly take a letter LABEL
// ("loại C", "phần A"), so there we only convert multi-letter numerals ("phần III"), never a lone
// letter. Ranges (with a dash) are unambiguous, so both tiers allow single letters there.
const ROMAN_CTX_STRONG =
  "thế\\s*k[ỷỉ]|thế\\s*chiến|chương|quý|kho[áa]|nhiệm\\s*k[ỳì]|k[ỳì]|đại\\s*hội|vòng|tập|quyển|điều|tháng|thứ";
const ROMAN_CTX_WEAK = "phần|mục|hạng|loại|cấp";

function romanToInt(s: string): number {
  let total = 0;
  for (let i = 0; i < s.length; i++) {
    const cur = ROMAN_VALUES[s[i]];
    const next = i + 1 < s.length ? ROMAN_VALUES[s[i + 1]] : 0;
    total += cur < next ? -cur : cur;
  }
  return total;
}

/** True only for an uppercase, well-formed Roman numeral (so lowercase letters stay letters). */
function isRoman(s: string): boolean {
  return s === s.toUpperCase() && ROMAN_RE.test(s);
}

// Valid calendar day / month, used to tell a date (5/8) from a fraction (5/20). A month must be
// 1–12; a day 1–31. When both hold we prefer the date reading (the common case in prose).
const isDay = (s: string): boolean => {
  const n = +s;
  return n >= 1 && n <= 31;
};
const isMonth = (s: string): boolean => {
  const n = +s;
  return n >= 1 && n <= 12;
};

function readDecimal(str: string): string {
  const [intp, frac] = str.split(",");
  const fracWords =
    frac.length === 1
      ? DIGITS[+frac]
      : frac
          .split("")
          .map((d) => (d === "5" ? "lăm" : DIGITS[+d]))
          .join(" ");
  return `${readNum(intp)} phẩy ${fracWords}`;
}

// Common units (spoken form). Matched after a number.
const UNITS: [RegExp, string][] = [
  [/km\/h/gi, "ki lô mét trên giờ"],
  [/\bkm\b/gi, "ki lô mét"],
  [/\bkg\b/gi, "ki lô gam"],
  [/\bcm\b/gi, "xen ti mét"],
  [/\bmm\b/gi, "mi li mét"],
  [/\bm2\b/gi, "mét vuông"],
  [/\bkwh\b/gi, "ki lô oát giờ"],
];

/** Expand numeric/date/time patterns in Vietnamese text into spoken words. */
export function normalizeVietnameseNumbers(text: string): string {
  let s = text;

  // Degree / temperature symbols → spoken Vietnamese. "°C"/"℃" → "độ xê", "°F"/"℉" → "độ ép",
  // a bare "°" (angles) → "độ". Runs before number expansion so "30°C" → "30 độ xê" → "…".
  s = s.replace(/℃/g, "°C").replace(/℉/g, "°F");
  s = s.replace(/°\s*C\b/gi, " độ xê").replace(/°\s*F\b/gi, " độ ép");
  s = s.replace(/°/g, " độ");

  // Roman numerals after a context word → Vietnamese cardinals. Runs before the isolated-capital
  // rule below (which would otherwise read "thế kỷ V" as "thế kỷ vê").
  //
  // Range first (dash makes it unambiguous): "thế kỷ XIX-XX" → "…mười chín đến hai mươi".
  const romanRange = new RegExp(
    `\\b(${ROMAN_CTX_STRONG}|${ROMAN_CTX_WEAK})(\\s+)([IVXLCDM]+)\\s*[-–]\\s*([IVXLCDM]+)\\b`,
    "gi",
  );
  s = s.replace(romanRange, (m, ctx, sp, r1, r2) =>
    isRoman(r1) && isRoman(r2)
      ? `${ctx}${sp}${readNumber(romanToInt(r1))} đến ${readNumber(romanToInt(r2))}`
      : m,
  );

  // Strong contexts: any valid numeral, incl. a single letter ("chương V" → "chương năm").
  const romanStrong = new RegExp(
    `\\b(${ROMAN_CTX_STRONG})(\\s+)([IVXLCDM]+)\\b`,
    "gi",
  );
  s = s.replace(romanStrong, (m, ctx, sp, roman) =>
    isRoman(roman) ? `${ctx}${sp}${readNumber(romanToInt(roman))}` : m,
  );

  // Weak (grade/section) contexts: multi-letter numerals only, so "phần III" converts but the
  // letter label "loại C" / "phần A" is left untouched.
  const romanWeak = new RegExp(
    `\\b(${ROMAN_CTX_WEAK})(\\s+)([IVXLCDM]{2,})\\b`,
    "gi",
  );
  s = s.replace(romanWeak, (m, ctx, sp, roman) =>
    isRoman(roman) ? `${ctx}${sp}${readNumber(romanToInt(roman))}` : m,
  );

  // Isolated capital letters (e.g. the "C"/"F" in "Độ C", single-letter labels) → spoken
  // names, so the phonemizer no longer drops them. The letter must be bounded by non-letters
  // on BOTH sides — using the full Vietnamese letter class, not JS's ASCII-only \b, so that a
  // capital followed by an accented vowel ("Tôi", "Mỹ") is NOT treated as an isolated letter.
  // Restricted to capitals to avoid rewriting lowercase unit letters (m, s, …).
  s = s.replace(
    /(^|[^A-Za-zÀ-ỹĐđ])([A-Z])(?![A-Za-zÀ-ỹĐđ])/g,
    (_m, pre: string, ch: string) =>
      `${pre} ${LETTER_NAMES[ch.toLowerCase()] ?? ch} `,
  );

  // Thousands separators: 1.000 / 1.234.567 → digits only (dot = thousands, comma = decimal).
  s = s.replace(/\d{1,3}(?:\.\d{3})+/g, (m) => m.replace(/\./g, ""));

  // Dates D/M/Y → "D tháng M năm Y".
  s = s.replace(
    /\b(\d{1,2})\/(\d{1,2})\/(\d{2,4})\b/g,
    (_m, d, mo, y) => `${readNum(d)} tháng ${readNum(mo)} năm ${readNum(y)}`,
  );

  // "ngày|mùng D/M" → keep the word, expand as a date.
  s = s.replace(
    /\b(ngày|mùng)\s+(\d{1,2})\/(\d{1,2})\b/gi,
    (_m, w, d, mo) => `${w} ${readNum(d)} tháng ${readNum(mo)}`,
  );

  // Date range sharing one month: "14 - 15/8" → "14 đến 15 tháng 8". Must run before the generic
  // fraction/range rules below, which would otherwise read the "15/8" as "mười lăm trên tám".
  s = s.replace(
    /\b(\d{1,2})\s*[-–]\s*(\d{1,2})\/(\d{1,2})\b/g,
    (m, d1, d2, mo) =>
      isDay(d1) && isDay(d2) && isMonth(mo)
        ? `${readNum(d1)} đến ${readNum(d2)} tháng ${readNum(mo)}`
        : m,
  );

  // Bare day/month "5/8" → "5 tháng 8", but only when both parts are a valid day and month.
  // Otherwise it's left untouched for the fraction rule ("5/20" → "năm trên hai mươi").
  s = s.replace(/\b(\d{1,2})\/(\d{1,2})\b/g, (m, d, mo) =>
    isDay(d) && isMonth(mo) ? `${readNum(d)} tháng ${readNum(mo)}` : m,
  );

  // Time HhMM → "X giờ [Y phút]".
  s = s.replace(/\b(\d{1,2})h(\d{1,2})?\b/gi, (_m, h, mm) => {
    let r = `${readNum(h)} giờ`;
    if (mm != null && parseInt(mm, 10) > 0) r += ` ${readNum(mm)} phút`;
    return r;
  });

  // Remaining numeric fraction X/Y → "X trên Y".
  s = s.replace(
    /\b(\d+)\/(\d+)\b/g,
    (_m, a, b) => `${readNum(a)} trên ${readNum(b)}`,
  );

  // Numeric range N-N → "N đến N".
  s = s.replace(
    /\b(\d+)\s*-\s*(\d+)\b/g,
    (_m, a, b) => `${readNum(a)} đến ${readNum(b)}`,
  );

  // Hyphen between a word and a number (Covid-19) → space.
  s = s
    .replace(/([A-Za-zÀ-ỹĐđ])-(\d)/g, "$1 $2")
    .replace(/(\d)-([A-Za-zÀ-ỹĐđ])/g, "$1 $2");

  // Negative number → "âm N".
  s = s.replace(/(^|[\s(])-(\d)/g, (_m, p, d) => `${p}âm ${d}`);

  // Percent.
  s = s.replace(
    /(\d+(?:,\d+)?)\s*%/g,
    (_m, a) => `${a.includes(",") ? readDecimal(a) : readNum(a)} phần trăm`,
  );

  // Split a number stuck to letters (10km → 10 km) so units resolve.
  s = s.replace(/(\d)([A-Za-zÀ-ỹ])/g, "$1 $2");
  for (const [re, rep] of UNITS) s = s.replace(re, rep);

  // Decimals.
  s = s.replace(/\b(\d+),(\d+)\b/g, (_m, a, b) => readDecimal(`${a},${b}`));

  // Plain integers.
  s = s.replace(/\d+/g, (m) => readNum(m));

  return s;
}
