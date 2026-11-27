import {
  buildLacunaContextExcerpt,
  convertContextLacunaeToDots,
  convertTargetLacunaeToBrackets,
  formatNormalizedLacunaForPrompt,
  normalizeLacunaeForApi,
  splitLacunaHighlightSegments,
  stripContextLacunae,
} from './lacuna';

describe('lacuna utils', () => {
  it('should convert contextual square-bracket lacunae to loose dots', () => {
    expect(convertContextLacunaeToDots('τὰ [...] αὐτὰ [....] ὑπὲρ')).toBe('τὰ ... αὐτὰ .... ὑπὲρ');
  });

  it('should not treat hyphen square-bracket lacunae as contextual lacunae', () => {
    expect(convertContextLacunaeToDots('τὰ [---] αὐτὰ')).toBe('τὰ [---] αὐτὰ');
  });

  it('should convert the asterisk target lacuna to brackets', () => {
    expect(convertTargetLacunaeToBrackets('τὰ *...* αὐτὰ *....* ὑπὲρ')).toBe('τὰ [...] αὐτὰ [....] ὑπὲρ');
  });

  it('should not convert hyphen target lacunae (*---*) to brackets', () => {
    expect(convertTargetLacunaeToBrackets('τὰ *---* αὐτὰ')).toBe('τὰ *---* αὐτὰ');
  });

  it('should neutralize context brackets before converting the target', () => {
    expect(normalizeLacunaeForApi('τὰ [...] αὐτὰ *...* ὑπὲρ')).toBe('τὰ ... αὐτὰ [...] ὑπὲρ');
  });

  it('should leave already normalized payloads unchanged', () => {
    expect(normalizeLacunaeForApi('τὰ ... αὐτὰ [...] ὑπὲρ')).toBe('τὰ ... αὐτὰ [...] ὑπὲρ');
  });

  it('should strip only valid contextual lacunae', () => {
    expect(stripContextLacunae('τὰ [...] αὐτὰ [κατ\'] *...* ὑπὲρ')).toBe('τὰ  αὐτὰ [κατ\'] *...* ὑπὲρ');
  });

  it('should convert normalized bracket lacuna back to asterisk syntax for prompt reuse', () => {
    expect(formatNormalizedLacunaForPrompt('τὰ ... αὐτὰ [...] ὑπὲρ')).toBe('τὰ ... αὐτὰ *...* ὑπὲρ');
  });

  it('should split text into plain and highlighted lacuna segments', () => {
    expect(splitLacunaHighlightSegments('τὰ [...] ὑπὲρ')).toEqual([
      { text: 'τὰ ', isLacuna: false },
      { text: '[...]', isLacuna: true },
      { text: ' ὑπὲρ', isLacuna: false },
    ]);
  });

  it('should leave short texts untruncated in buildLacunaContextExcerpt', () => {
    const res = buildLacunaContextExcerpt('τὰ   [...]   ὑπὲρ');
    expect(res).toEqual({
      text: 'τὰ [...] ὑπὲρ',
      isTruncated: false,
      truncatedLeft: false,
      truncatedRight: false,
    });
  });

  it('should center excerpt around middle lacuna and truncate both sides on word boundaries', () => {
    const longPassage =
      'πρῶτον μὲν οὖν ἄξιον ἐξετάσαι περὶ τῆς φύσεως καὶ τῆς ἀρχῆς τῶν λόγων ' +
      'οὓς ἔλεγεν [....] τοῖς μαθηταῖς ἐν τῇ διατριβῇ περὶ δικαιοσύνης καὶ σωφροσύνης τελείως';
    const res = buildLacunaContextExcerpt(longPassage, { contextChars: 28, maxTotalChars: 70 });
    expect(res.isTruncated).toBeTrue();
    expect(res.truncatedLeft).toBeTrue();
    expect(res.truncatedRight).toBeTrue();
    expect(res.text).toContain('[....]');
    // Nessuna parola spezzata ai bordi
    expect(longPassage).toContain(res.text);
  });

  it('should truncate only right when lacuna is near the start and only left when near the end', () => {
    const startPassage =
      'ἔλεγεν [....] τοῖς μαθηταῖς ἐν τῇ διατριβῇ περὶ δικαιοσύνης καὶ σωφροσύνης καὶ φιλίας τελείως';
    const startRes = buildLacunaContextExcerpt(startPassage, { contextChars: 24, maxTotalChars: 56 });
    expect(startRes.isTruncated).toBeTrue();
    expect(startRes.truncatedLeft).toBeFalse();
    expect(startRes.truncatedRight).toBeTrue();
    expect(startRes.text).toContain('ἔλεγεν [....]');

    const endPassage =
      'πρῶτον μὲν οὖν ἄξιον ἐξετάσαι περὶ τῆς φύσεως καὶ τῆς ἀρχῆς τῶν λόγων οὓς [....] ἔφη';
    const endRes = buildLacunaContextExcerpt(endPassage, { contextChars: 24, maxTotalChars: 56 });
    expect(endRes.isTruncated).toBeTrue();
    expect(endRes.truncatedLeft).toBeTrue();
    expect(endRes.truncatedRight).toBeFalse();
    expect(endRes.text).toContain('[....] ἔφη');
  });

  it('should truncate cleanly on word boundary when text has no lacuna marker', () => {
    const plain = 'λόγος μακρὸς περὶ φιλοσοφίας καὶ ῥητορικῆς ἐν ταῖς σχολαῖς';
    const res = buildLacunaContextExcerpt(plain, { maxTotalChars: 25 });
    expect(res.isTruncated).toBeTrue();
    expect(res.truncatedLeft).toBeFalse();
    expect(res.truncatedRight).toBeTrue();
    expect(res.text.length).toBeLessThanOrEqual(25);
    expect(plain.startsWith(res.text)).toBeTrue();
  });
});
