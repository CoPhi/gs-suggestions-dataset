# Audit Qualità Dataset (`rag-test-dataset.csv`)

## 1. Riepilogo Generale

- **Righe totali nel CSV**: `374`
- **Righe vuote escluse**: `17`
- **Casi sanati meccanicamente**: `14`
- **Casi in quarantena (da correggere / senza gold canonico)**: `25`
- **Casi validi utilizzabili**: `332`
- **Distribuzione validi per difficoltà**: `{1: 147, 2: 119, 3: 66}`
- **Distribuzione validi per papiro**: `{'PHerc. 1032': 169, 'PHerc. 1018': 25, 'PHerc. 1020': 100, 'PHerc. 1004': 38}`
- **Casi multi-parola (tra i validi)**: `64`

## 2. Subset Stratificato Bloccato

- **Dimensione subset**: `250` (target `250`, seed `42`)
- **Difficoltà nel subset**: `{'1': 92, '2': 92, '3': 66}`
- **Papiri nel subset**: `{'PHerc. 1004': 31, 'PHerc. 1018': 19, 'PHerc. 1020': 74, 'PHerc. 1032': 126}`
- **Tipologie lacuna nel subset**: `{'default': 162, 'suffix': 69, 'word': 19}`
- **Casi multi-parola nel subset**: `62`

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
| `gs-0188` | 1 | PHerc. 1032 Col. 23 | `*..*αρ ἀϲφαλῶϲ ἂν δὴ ἐντευθὲν εἴποι Mέντωρ` | `αρ` | `ἀτὰρ` | `gold_mismatch_vs_word (αρ vs ἀτὰρ)` |
| `gs-0213` | 2 | PHerc. 1018 Col. 37 | `ὁ δὲ δ*.....*οϲ Χρύϲιπποσ Ἀπολλωνίου ὑιὸϲ Σολεὺϲ γέγονε` | `διαδοχ` | `διάδοχοϲ` | `prefix_boundary_duplication (δ + διαδοχ)` |
| `gs-0227` | 3 | PHerc. 1020 Col. 104 | `ἡ γὰρ δόκηϲιϲ ἐϲ*.....*ξα ἀκατάληπτοϲ` | `εϲτιν δο` | `ἐϲτιν δόξα` | `gold_mismatch_vs_word (εϲτιν δο vs ἐϲτιν δόξα)` |
| `gs-0288` | 3 | PHerc. 1020 Col. 108 | `λόγον δὲ λέγω τὸν κατὰ φύϲιν *..*ι τοῖϲ λογικοῖϲ ὑπάρχοντα.` | `αϲ` | `πᾶϲι` | `missing_prefix_in_gold (αϲ vs πᾶϲι)` |
| `gs-0293` | 2 | PHerc. 1020 Col. 110 | `κατὰ τὸν ἐξαπατώμενον, οὔτ’ ἄλλου ἂν τόνδε, ἱκανὸν ὄντα ἐν τῶι...` | `εν` | `περιγενέϲθαι` | `gold_mismatch_vs_word (εν vs περιγενέϲθαι)` |
| `gs-0329` | 2 | PHerc. 1004 Col. 39 | `*.*υκουν οἱ τούτων τι δοκιμάζοντεϲ, ῥητορεύειν δὲ μὴ βουλόμενο...` | `υ` | `οὐκοῦν` | `suffix_boundary_duplication (υ + υκουν)` |
| `gs-0358` | — | PHerc. 1004 Col. 60 | `οὐ τοίνυν ἀποδοὺϲ εὖ καὶ ἀντιποιού*μενοϲ* πείθειν τὰ πλήθη μᾶλ...` | `—` | `—` | `missing_gold_and_difficulty` |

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
| `gs-0168` | 3 | `inline_gold_masked` | `ετι ν` | `ετι ν` |
| `gs-0175#2` | 2 | `duplicate_id_disambiguated` | `γμα` | `γμα` |
| `gs-0197` | 3 | `inline_gold_masked` | `επι των γ` | `επι των γ` |
| `gs-row-345` | 2 | `synthetic_id` | `περι` | `περι` |