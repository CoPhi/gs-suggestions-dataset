# Audit Qualità Dataset (`rag-test-dataset.csv`)

## 1. Riepilogo Generale

- **Righe totali nel CSV**: `1000`
- **Righe vuote escluse**: `461`
- **Casi sanati meccanicamente**: `75`
- **Casi in quarantena (da correggere / senza gold canonico)**: `33`
- **Casi validi utilizzabili**: `506`
- **Distribuzione validi per difficoltà**: `{1: 210, 2: 194, 3: 102}`
- **Distribuzione validi per papiro**: `{'PHerc. 1032': 196, 'PHerc. 1018': 25, 'PHerc. 1020': 100, 'PHerc. 1004': 181, 'PHerc. 1021': 4}`
- **Casi multi-parola (tra i validi)**: `99`

## 2. Split Stratificato Group-Disjoint (ICL/Dev vs Test)

- **Modalità Group-Disjoint**: `True` (`58` cluster totali: `12` ICL/Dev, `46` Test)
- **Overlap colonne condivise**: `0` | **Overlap sottostringhe (>= 25 car.)**: `0`
- **Split ICL/Dev (`train`)**: `105` casi (20.8%) — Difficoltà: `{'1': 45, '2': 40, '3': 20}` — Multi-parola: `21`
- **Split Valutazione (`test`)**: `401` casi — Difficoltà: `{'1': 165, '2': 154, '3': 82}` — Papiri: `{'PHerc. 1004': 145, 'PHerc. 1018': 19, 'PHerc. 1020': 77, 'PHerc. 1021': 4, 'PHerc. 1032': 156}` — Multi-parola: `78`

## 3. Casi Quarantenati / Da Correggere nel CSV

| ID | Diff. | Provenienza | Contesto (estratto) | `Supplemento Caretteri` | `Supplemento Parole` | Motivo |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `gs-0001` | — | PHerc. | `οὐκ ἂν ἀληθῆ λέγοιεν φάμενοι δύνα*..*αι τοὺς ἀκούοντας πείθειν` | `—` | `—` | `missing_gold_and_difficulty` |
| `gs-0025` | 2 | PHerc. 1032 Col. 73 | `ὅτε ἤρξω *...*εψιν αὐτοῦ διερωτᾶν, οἴεται δὲ καὶ τόδ’ ὅμοιον ὂ...` | `ϲκε` | `ϲκέψιν` | `suffix_boundary_duplication (ϲκε + εψιν)` |
| `gs-0042` | 3 | PHerc. 1032 Col. 73 | `τὸ καὶ ὕειν μῦθοϲ νέοϲ. τόδε δ’ ἐν *..........* τὸ μὲν` | `εν τωι μυθωι` | `τῶι μύθωι` | `left_context_duplication (εν + εν τωι μυθωι)` |
| `gs-0061` | 3 | PHerc. 1032 Col. 71 | `καὶ γὰρ καὶ ὁλοϲχερῶϲ γε μηθὲν ἰκανὸν περὶ *.......*ματων` | `—` | `—` | `open_alternatives_only` |
| `gs-0081` | 1 | PHerc. 1032 Col. 66 | `προεξεργαζώμεθα δὲ τὰϲ ἐπαγω*...*` | `ξεργαζω` | `ἐπαγωγὰϲ` | `gold_mismatch_vs_word (ξεργαζω vs ἐπαγωγὰϲ)` |
| `gs-0082` | 3 | PHerc. 1032 Col. 66 | `προεξεργαζώμεθα δὲ τὰϲ ἐπαγωγὰϲ *.....* κ̣α̣τὰ μέροϲ` | `—` | `—` | `open_alternatives_only` |
| `gs-0098` | 3 | PHerc. 1032 Col. 63 | `*...........*θαι ὑπὲρ τῶν πραγμάτων ὀρθῶϲ καὶ χρηϲιμῶϲ ἡ τοῦ β...` | `τωι δε κρινεϲθαι` | `τῶι δὲ κρίνεϲθαι` | `gold_mismatch_vs_word (τωι δε κρινεϲθαι vs τῶι δὲ κρίνεϲθαι)` |
| `gs-0111` | 3 | PHerc. 1032 Col. 59 | `οὐκ ἔλεγε κατὰ τὸν λόγον παράπαν *.......*επον τάχα νίκην οὐ π...` | `ει και το πρε` | `εἰ καὶ τὸ πρὲπον` | `suffix_boundary_duplication (ει και το πρε + επον)` |
| `gs-0125` | 2 | PHerc. 1032 Col. 58 | `εἰ μόνοϲ ὁ πλημμελῶν λαλεῖν ὀκνήϲειε, οὕτωϲ ῥήτωρ πάνυ ἐμφαίνε...` | `ιρ` | `ἀπῆγε` | `gold_mismatch_vs_word (ιρ vs ἀπῆγε)` |
| `gs-0140` | 3 | PHerc. 1032 Col. 56 | `τοῦδε διεϲταλμένου *.....*ο μὴ ἐν κοιναῖϲ ταῖϲ διαλέκτοιϲ κατα...` | `αλλα το` | `ἀλλὰ τὸ` | `suffix_boundary_duplication (αλλα το + ο)` |
| `gs-0143` | 3 | PHerc. 1032 Col. 56 | `τοῦδε διεϲταλμένου ἀλλὰ τὸ μὴ ἐν κοιναῖϲ ταῖϲ διαλέκτοιϲ καταλ...` | `ϲυνιϲταται` | `ϲυνίϲταται` | `gold_mismatch_vs_word (ϲυνιϲταται vs ϲυνίϲταται)` |
| `gs-0146` | 3 | PHerc. 1032 Col. 56 | `ϲυνίϲταται νῦν τὰ δηλούμενα αὐτοῦ *.......*ηφ’ ἡ κρίϲιϲ τὸ δῆλ...` | `επει ειληφ` | `ἐπεὶ εἴληφ’` | `gold_mismatch_vs_word (επει ειληφ vs ἐπεὶ εἴληφ’)` |
| `gs-0148` | 3 | PHerc. 1032 Col. 56 | `ϲυνίϲταται νῦν τὰ δηλούμενα αὐτοῦ ἐπεὶ εἴληφ’ ἡ κρίϲιϲ τὸ δη*....` | `ηλον ει` | `δῆλον εἰϲ` | `prefix_boundary_duplication (δη + ηλον ει)` |
| `gs-0150` | 2 | PHerc. 1032 Col. 56 | `ϲυνίϲταται νῦν τὰ δηλούμενα αὐτοῦ ἐπεὶ εἴληφ’ ἡ κρίϲιϲ τὸ δῆλο...` | `μη` | `μὴ` | `suffix_boundary_duplication (μη + η)` |
| `gs-0152` | 2 | PHerc. 1032 Col. 56 | `κᾶν μὴ τὰ κεὶμενα κ*.....* ἐκεῖ εὐρισκηται` | `—` | `—` | `open_alternatives_only` |
| `gs-0158` | 2 | PHerc. 1032 Col. 55 | `λεγειν ϲτείρωϲιν τῶν κοινῶν διαλέκτων ἄλογωϲ καὶ δὴ καὶ *........` | `μαλλον` | `μᾶλλον` | `gold_mismatch_vs_word (μαλλον vs μᾶλλον)` |
| `gs-0164` | 1 | PHerc. 1032 Col. 46 | `“ὁπὼϲ”, ἔφη, “τοῦτο λέγειϲ;”. “Ἡ ϲ*.*φια δήπου, ἦν δ’ ἐγὼ, εὖτ...` | `ι` | `ϲοφία` | `gold_mismatch_vs_word (ι vs ϲοφία)` |
| `gs-0167` | 3 | PHerc. 1032 Col. 46 | `τοῦτο γε κἂν παῖ*..*νοιη”` | `ϲ γν` | `παῖϲ γνοίη` | `suffix_boundary_duplication (ϲ γν + νοιη)` |
| `gs-0188` | 1 | PHerc. 1032 Col. 23 | `*..*αρ ἀϲφαλῶϲ ἂν δὴ ἐντευθὲν εἴποι Μέντωρ` | `αρ` | `ἀτὰρ` | `gold_mismatch_vs_word (αρ vs ἀτὰρ)` |
| `gs-0213` | 2 | PHerc. 1018 Col. 37 | `ὁ δὲ δ*.....*οϲ Χρύϲιπποσ Ἀπολλωνίου ὑιὸϲ Σολεὺϲ γέγονε` | `διαδοχ` | `διάδοχοϲ` | `prefix_boundary_duplication (δ + διαδοχ)` |
| `gs-0227` | 3 | PHerc. 1020 Col. 104 | `ἡ γὰρ δόκηϲιϲ ἐϲ*.....*ξα ἀκατάληπτοϲ` | `εϲτιν δο` | `ἐϲτιν δόξα` | `gold_mismatch_vs_word (εϲτιν δο vs ἐϲτιν δόξα)` |
| `gs-0288` | 3 | PHerc. 1020 Col. 108 | `λόγον δὲ λέγω τὸν κατὰ φύϲιν *..*ι τοῖϲ λογικοῖϲ ὑπάρχοντα.` | `αϲ` | `πᾶϲι` | `missing_prefix_in_gold (αϲ vs πᾶϲι)` |
| `gs-0293` | 2 | PHerc. 1020 Col. 110 | `κατὰ τὸν ἐξαπατώμενον, οὔτ’ ἄλλου ἂν τόνδε, ἱκανὸν ὄντα ἐν τῶι...` | `εν` | `περιγενέϲθαι` | `gold_mismatch_vs_word (εν vs περιγενέϲθαι)` |
| `gs-0329` | 2 | PHerc. 1004 Col. 39 | `*.*υκουν οἱ τούτων τι δοκιμάζοντεϲ, ῥητορεύειν δὲ μὴ βουλόμενο...` | `υ` | `οὐκοῦν` | `suffix_boundary_duplication (υ + υκουν)` |
| `gs-0391` | 3 | PHerc. 1004 Col. 62 | `ἀλλ’ ἔν γε τῶι προθύμωι τῶν δυνάμεων φηϲὶν οὐ μόνον ὃ δεῖ τοῖ*...` | `c πολ` | `τοῖσ πολιτικοῖϲ` | `gold_mismatch_vs_word (σ πολ vs τοῖσ πολιτικοῖϲ)` |
| `gs-0405` | 2 | PHerc. 1004 Col. 63 | `τῶν κατὰ τὰσ διδασκαλίαϲ ἐξάρχειν αὖθισ ἀξιούν*..*ν ἔτι, οἱονε...` | `ων` | `ἀξιούντων` | `gold_mismatch_vs_word (ων vs ἀξιούντων)` |
| `gs-0452` | 1 | PHerc. 1004 Col. 69 | `ἀληθεῖϲ δὲ καὶ χα*.*ιενταϲ καὶ καλοὺϲ εἶναι ϲυγχωρήϲουϲιν μέν,...` | `ι` | `χαρίενταϲ` | `gold_mismatch_vs_word (ι vs χαρίενταϲ)` |
| `gs-0453` | 3 | PHerc. 1004 Col. 69 | `ἀληθεῖϲ δὲ καὶ χαρι*.........* καλοὺϲ εἶναι ϲυγχωρήϲουϲιν μέν,...` | `ιενταϲ και` | `χαρίενταϲ καὶ` | `prefix_boundary_duplication (χαρι + ιενταϲ και)` |
| `gs-0470` | 1 | PHerc. 1032 Col. 76 | `τάχα γὰρ θανάϲιμόν τι αἰτήϲει, ὥστ’ αὐτῶι τὸν θεὸν θανα*.*ον ἐ...` | `α` | `θάνατον` | `gold_mismatch_vs_word (α vs θάνατον)` |
| `gs-0488` | 2 | PHerc. 1032 Col. 79 | `τῶι ἰατρῶι δὲ καὶ γεωργῶι καὶ τοῖϲ ἄλλοιϲ ἄπαϲιν τεχνίταιϲ προ...` | `κει` | `πρόκειται` | `prefix_boundary_duplication (προκ + κει)` |
| `gs-0502` | 2 | PHerc. 1004 Col. 80 | `καὶ μὴδ’ αἱρετὸν εἶναι τὸ καθόλου φρ*..*ειν· ἀλλά τι ἐφρόνηϲεν...` | `ει` | `φρονεῖν` | `gold_mismatch_vs_word (ει vs φρονεῖν)` |
| `gs-0513` | 1 | PHerc. 1004 Col. 83 | `οὐ μὴν ἀλλὰ ταῦτά γε τὰ ϲυμφέροντα *.*αι ἀϲύμφορα, ὧν ἐπεμνήϲθ...` | `ι` | `καὶ` | `gold_mismatch_vs_word (ι vs καὶ)` |
| `gs-0531` | 2 | PHerc. 1004 Col. 85 | `ὁ δέ τιϲιν ᾿Αριϲτωνείοιϲ ὑπομνήμαϲιν ἐπιτρέπει, ἐν οἷϲ ἐϲτι μὲ...` | `πλει` | `πλείω` | `suffix_boundary_duplication (πλει + ιω)` |

## 4. Casi Sanati Automaticamente al Caricamento

| ID | Diff. | Interventi applicati | Gold originale | Gold normalizzato |
| :--- | :---: | :--- | :--- | :--- |
| `gs-0017` | 3 | `bare_dots_converted` | `λλ` | `λλ` |
| `gs-0020` | 1 | `latin_homoglyph_fixed` | `i` | `ι` |
| `gs-0021` | 3 | `multi_gold_slash` | `γεν η/γορει` | `γεν η / γορει` |
| `gs-0022` | 3 | `latin_homoglyph_fixed` | `ρθo` | `ρθο` |
| `gs-0034` | 2 | `editorial_brackets_cleaned` | `εχο` | `εχο` |
| `gs-0035` | 2 | `editorial_brackets_cleaned` | `απρα` | `απρα` |
| `gs-0040` | 3 | `editorial_brackets_cleaned` | `μυθοϲ` | `μυθοϲ` |
| `gs-0072` | 1 | `latin_homoglyph_fixed` | `o` | `ο` |
| `gs-0078` | 3 | `multi_lacuna_disambiguated` | `κ αν` | `κ αν` |
| `gs-0101` | 2 | `inline_gold_masked` | `α επεται` | `α επεται` |
| `gs-0105` | 3 | `fragment_latin_homoglyph_fixed` | `μαθειν τ` | `μαθειν τ` |
| `gs-0168` | 3 | `inline_gold_masked` | `ετι ν` | `ετι ν` |
| `gs-0175#2` | 2 | `duplicate_id_disambiguated` | `γμα` | `γμα` |
| `gs-0188` | 1 | `fragment_latin_homoglyph_fixed` | `αρ` | `αρ` |
| `gs-0189` | 2 | `fragment_latin_homoglyph_fixed` | `εντευ` | `εντευ` |
| `gs-0197` | 3 | `inline_gold_masked` | `επι των γ` | `επι των γ` |
| `gs-0307` | 2 | `fragment_latin_homoglyph_fixed` | `ευ` | `ευ` |
| `gs-0308` | 1 | `fragment_latin_homoglyph_fixed` | `ξ` | `ξ` |
| `gs-0309` | 2 | `fragment_latin_homoglyph_fixed` | `δε` | `δε` |
| `gs-0310` | 1 | `fragment_latin_homoglyph_fixed` | `υ` | `υ` |
| `gs-0311` | 2 | `fragment_latin_homoglyph_fixed` | `οφ` | `οφ` |
| `gs-0312` | 2 | `fragment_latin_homoglyph_fixed` | `πετεϲι` | `πετεϲι` |
| `gs-0313` | 3 | `fragment_latin_homoglyph_fixed` | `οιϲ αποκρι` | `οιϲ αποκρι` |
| `gs-row-345` | 2 | `synthetic_id` | `περι` | `περι` |
| `gs-0374` | 2 | `multi_lacuna_disambiguated` | `ει` | `ει` |
| `gs-0389` | 2 | `fragment_latin_homoglyph_fixed` | `οθυ` | `οθυ` |
| `gs-0390` | 3 | `fragment_latin_homoglyph_fixed` | `εων φησιν` | `εων φησιν` |
| `gs-0391` | 3 | `gold_word_latin_homoglyph_fixed, latin_homoglyph_fixed` | `c πολ` | `σ πολ` |
| `gs-0394` | 2 | `fragment_latin_homoglyph_fixed` | `των` | `των` |
| `gs-0395` | 1 | `fragment_latin_homoglyph_fixed` | `ι` | `ι` |
| `gs-0396` | 2 | `fragment_latin_homoglyph_fixed` | `μην` | `μην` |
| `gs-0397` | 3 | `fragment_latin_homoglyph_fixed` | `ι η` | `ι η` |
| `gs-0398` | 3 | `fragment_latin_homoglyph_fixed, gold_word_latin_homoglyph_fixed` | `οροϲ επι` | `οροϲ επι` |
| `gs-0399` | 2 | `fragment_latin_homoglyph_fixed` | `κα` | `κα` |
| `gs-0401` | 1 | `fragment_latin_homoglyph_fixed` | `κ` | `κ` |
| `gs-0402` | 1 | `fragment_latin_homoglyph_fixed` | `διδα` | `διδα` |
| `gs-0403` | 3 | `fragment_latin_homoglyph_fixed` | `αϲ εξ` | `αϲ εξ` |
| `gs-0404` | 2 | `fragment_latin_homoglyph_fixed` | `αυθ` | `αυθ` |
| `gs-0405` | 2 | `fragment_latin_homoglyph_fixed` | `ων` | `ων` |
| `gs-0406` | 2 | `fragment_latin_homoglyph_fixed, latin_homoglyph_fixed` | `oio` | `οιο` |
| `gs-0407` | 3 | `fragment_latin_homoglyph_fixed` | `το τ` | `το τ` |
| `gs-0408` | 2 | `fragment_latin_homoglyph_fixed` | `ταϲτ` | `ταϲτ` |
| `gs-0409` | 3 | `fragment_latin_homoglyph_fixed` | `ιϲ πε` | `ιϲ πε` |
| `gs-0436` | 3 | `fragment_latin_homoglyph_fixed` | `και δυνα` | `και δυνα` |
| `gs-0437` | 3 | `fragment_latin_homoglyph_fixed` | `ου κα` | `ου κα` |
| `gs-0438` | 1 | `fragment_latin_homoglyph_fixed` | `ι` | `ι` |
| `gs-0439` | 3 | `fragment_latin_homoglyph_fixed` | `η ϲκε` | `η ϲκε` |
| `gs-0440` | 1 | `fragment_latin_homoglyph_fixed` | `ι` | `ι` |
| `gs-0457` | 3 | `fragment_latin_homoglyph_fixed` | `ηι αυ` | `ηι αυ` |
| `gs-0458` | 1 | `fragment_latin_homoglyph_fixed` | `κ` | `κ` |
| `gs-0459` | 1 | `fragment_latin_homoglyph_fixed` | `ν` | `ν` |
| `gs-0460` | 2 | `fragment_latin_homoglyph_fixed` | `ιϲτηι` | `ιϲτηι` |
| `gs-0461` | 2 | `fragment_latin_homoglyph_fixed` | `τιϲ` | `τιϲ` |
| `gs-0462` | 1 | `fragment_latin_homoglyph_fixed` | `ϲ` | `ϲ` |
| `gs-0463` | 2 | `fragment_latin_homoglyph_fixed` | `ϲ` | `ϲ` |
| `gs-0464` | 2 | `fragment_latin_homoglyph_fixed` | `ϲον` | `ϲον` |
| `gs-0465` | 1 | `fragment_latin_homoglyph_fixed` | `ρι` | `ρι` |
| `gs-0466` | 1 | `fragment_latin_homoglyph_fixed` | `υ` | `υ` |
| `gs-0467` | 2 | `fragment_latin_homoglyph_fixed` | `αι` | `αι` |
| `gs-0468` | 2 | `fragment_latin_homoglyph_fixed` | `υ` | `υ` |
| `gs-0469` | 2 | `fragment_latin_homoglyph_fixed` | `να` | `να` |
| `gs-0470` | 1 | `fragment_latin_homoglyph_fixed` | `α` | `α` |
| `gs-0471` | 1 | `fragment_latin_homoglyph_fixed` | `α` | `α` |
| `gs-0472` | 3 | `fragment_latin_homoglyph_fixed` | `υν δ` | `υν δ` |
| `gs-0473` | 3 | `fragment_latin_homoglyph_fixed` | `αγειν οδυ` | `αγειν οδυ` |
| `gs-0474` | 3 | `fragment_latin_homoglyph_fixed` | `ιθοντα παρ` | `ιθοντα παρ` |
| `gs-0475` | 3 | `fragment_latin_homoglyph_fixed` | `οι β` | `οι β` |
| `gs-0476` | 1 | `fragment_latin_homoglyph_fixed` | `π` | `π` |
| `gs-0477` | 2 | `fragment_latin_homoglyph_fixed` | `ν` | `ν` |
| `gs-0478` | 2 | `fragment_latin_homoglyph_fixed` | `ϲ` | `ϲ` |
| `gs-0479` | 3 | `fragment_latin_homoglyph_fixed` | `ι κ` | `ι κ` |
| `gs-0480` | 2 | `fragment_latin_homoglyph_fixed` | `ι` | `ι` |
| `gs-0481` | 2 | `fragment_latin_homoglyph_fixed` | `ϲ` | `ϲ` |
| `gs-0491` | 1 | `fragment_latin_homoglyph_fixed` | `τ` | `τ` |
| `gs-0492` | 2 | `fragment_latin_homoglyph_fixed` | `οει` | `οει` |