import { describe, expect, it } from 'vitest';

import { chunkVietnamese } from '../tts/text/chunk';
import { phonemizeVietnamese } from '../tts/text/g2p.vi';
import { normalizeVietnameseNumbers } from '../tts/text/normalize.vi';
import { substituteWholeWords } from '../tts/text/substitute';
import { MAX_TOKENS, phonemesToIds } from '../tts/text/vocab';

describe('normalizeVietnameseNumbers', () => {
  it('reads cardinals with Vietnamese rules', () => {
    expect(normalizeVietnameseNumbers('21')).toBe('hai mươi mốt');
    expect(normalizeVietnameseNumbers('15')).toBe('mười lăm');
    expect(normalizeVietnameseNumbers('105')).toBe('một trăm lẻ năm');
  });

  it('treats dots between digits as thousands separators', () => {
    expect(normalizeVietnameseNumbers('1.000')).toBe('một nghìn');
  });

  it('reads dates and times', () => {
    expect(normalizeVietnameseNumbers('2/9/1945')).toBe('hai tháng chín năm một nghìn chín trăm bốn mươi lăm');
    expect(normalizeVietnameseNumbers('7h30')).toBe('bảy giờ ba mươi phút');
  });

  it('reads roman numerals only after a context word', () => {
    expect(normalizeVietnameseNumbers('thế kỷ XX')).toBe('thế kỷ hai mươi');
    expect(normalizeVietnameseNumbers('loại C')).toBe('loại  xê ');
  });
});

describe('phonemizeVietnamese', () => {
  it('produces only symbols the model knows', () => {
    const ipa = phonemizeVietnamese('Xin chào Việt Nam, tôi có 3 con mèo.');
    expect(ipa.length).toBeGreaterThan(0);
    // BOS + EOS + one id per known phoneme: nothing may be silently dropped.
    expect(phonemesToIds(ipa)).toHaveLength([...ipa].length + 2);
  });

  it('keeps sentence punctuation', () => {
    expect(phonemizeVietnamese('Chào bạn!')).toMatch(/!$/);
  });
});

describe('chunkVietnamese', () => {
  it('keeps every batch under the token limit', () => {
    const long = 'Hôm nay trời đẹp và chúng tôi đi dạo trong công viên. '.repeat(40);
    const batches = chunkVietnamese(long);
    expect(batches.length).toBeGreaterThan(1);
    for (const b of batches) expect(phonemesToIds(b).length).toBeLessThanOrEqual(MAX_TOKENS);
  });

  it('does not split numbers on thousands separators', () => {
    const batches = chunkVietnamese('Giá là 300.000 đồng.');
    expect(batches).toHaveLength(1);
    expect(batches[0]).toBe(phonemizeVietnamese('Giá là 300.000 đồng.'));
  });
});

describe('substituteWholeWords', () => {
  it('replaces whole words only, longest first', () => {
    const pairs: [string, string][] = [
      ['TP', 'thành phố'],
      ['TPHCM', 'thành phố Hồ Chí Minh'],
    ];
    expect(substituteWholeWords('Tôi ở TPHCM và TP Huế', pairs)).toBe(
      'Tôi ở thành phố Hồ Chí Minh và thành phố Huế',
    );
    expect(substituteWholeWords('STOP', [['TP', 'x']])).toBe('STOP');
  });
});
