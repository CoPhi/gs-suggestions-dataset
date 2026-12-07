# Audit Qualità Dataset (`rag-test-dataset.csv`)

## 1. Riepilogo Generale

- **Righe totali nel CSV**: `1000`
- **Righe vuote escluse**: `80`
- **Casi sanati meccanicamente**: `91`
- **Casi in quarantena (da correggere / senza gold canonico)**: `74`
- **Casi validi utilizzabili**: `846`
- **Distribuzione validi per difficoltà**: `{1: 287, 2: 309, 3: 250}`
- **Distribuzione validi per papiro**: `{'PHerc. 1032': 197, 'PHerc. 1018': 25, 'PHerc. 1020': 100, 'PHerc. 1004': 181, 'PHerc. 1021': 191, 'PHerc. 164': 6, 'PHerc. 1390': 39, 'PHerc. 1506': 72, 'PHerc. 1014': 35}`
- **Casi multi-parola (tra i validi)**: `247`

## 2. Split Stratificato Group-Disjoint (ICL/Dev vs Test)

- **Modalità Group-Disjoint**: `True` (`102` cluster totali: `23` ICL/Dev, `79` Test)
- **Overlap colonne condivise**: `0` | **Overlap sottostringhe (>= 25 car.)**: `0`
- **Split ICL/Dev (`train`)**: `176` casi (20.8%) — Difficoltà: `{'1': 56, '2': 59, '3': 61}` — Multi-parola: `60`
- **Split Valutazione (`test`)** (campionamento `proportional`, target `500`): `500` casi — Difficoltà: `{'1': 173, '2': 186, '3': 141}` — Papiri: `{'PHerc. 1004': 105, 'PHerc. 1014': 21, 'PHerc. 1018': 14, 'PHerc. 1020': 59, 'PHerc. 1021': 115, 'PHerc. 1032': 116, 'PHerc. 1390': 23, 'PHerc. 1506': 43, 'PHerc. 164': 4}` — Multi-parola: `139`

## 3. Casi Quarantenati / Da Correggere nel CSV

| ID | Diff. | Provenienza | Contesto (estratto) | `Supplemento Caretteri` | `Supplemento Parole` | Motivo |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `gs-0001` | — | PHerc. | `οὐκ ἂν ἀληθῆ λέγοιεν φάμενοι δύνα*..*αι τοὺϲ ἀκούονταϲ πείθειν` | `—` | `—` | `missing_gold_and_difficulty` |
| `gs-0025` | 2 | PHerc. 1032 Col. 73 | `ὅτε ἤρξω *...*εψιν αὐτοῦ διερωτᾶν, οἴεται δὲ καὶ τόδ’ ὅμοιον ὂ...` | `ϲκε` | `ϲκέψιν` | `suffix_boundary_duplication (ϲκε + εψιν)` |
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
| `gs-0152` | 2 | PHerc. 1032 Col. 56 | `κᾶν μὴ τὰ κεὶμενα κ*.....* ἐκεῖ εὐριϲκηται` | `—` | `—` | `open_alternatives_only` |
| `gs-0158` | 2 | PHerc. 1032 Col. 55 | `λεγειν ϲτείρωϲιν τῶν κοινῶν διαλέκτων ἄλογωϲ καὶ δὴ καὶ *........` | `μαλλον` | `μᾶλλον` | `gold_mismatch_vs_word (μαλλον vs μᾶλλον)` |
| `gs-0164` | 1 | PHerc. 1032 Col. 46 | `“ὁπὼϲ”, ἔφη, “τοῦτο λέγειϲ;”. “Ἡ ϲ*.*φια δήπου, ἦν δ’ ἐγὼ, εὖτ...` | `ι` | `ϲοφία` | `gold_mismatch_vs_word (ι vs ϲοφία)` |
| `gs-0167` | 3 | PHerc. 1032 Col. 46 | `τοῦτο γε κἂν παῖ*..*νοιη”` | `ϲ γν` | `παῖϲ γνοίη` | `suffix_boundary_duplication (ϲ γν + νοιη)` |
| `gs-0188` | 1 | PHerc. 1032 Col. 23 | `*..*αρ ἀϲφαλῶϲ ἂν δὴ ἐντευθὲν εἴποι Μέντωρ` | `αρ` | `ἀτὰρ` | `gold_mismatch_vs_word (αρ vs ἀτὰρ)` |
| `gs-0213` | 2 | PHerc. 1018 Col. 37 | `ὁ δὲ δ*.....*οϲ Χρύϲιπποϲ Ἀπολλωνίου ὑιὸϲ ϲολεὺϲ γέγονε` | `διαδοχ` | `διάδοχοϲ` | `prefix_boundary_duplication (δ + διαδοχ)` |
| `gs-0227` | 3 | PHerc. 1020 Col. 104 | `ἡ γὰρ δόκηϲιϲ ἐϲ*.....*ξα ἀκατάληπτοϲ` | `εϲτιν δο` | `ἐϲτιν δόξα` | `gold_mismatch_vs_word (εϲτιν δο vs ἐϲτιν δόξα)` |
| `gs-0288` | 2 | PHerc. 1020 Col. 108 | `λόγον δὲ λέγω τὸν κατὰ φύϲιν *..*ι τοῖϲ λογικοῖϲ ὑπάρχοντα.` | `αϲ` | `πᾶϲι` | `missing_prefix_in_gold (αϲ vs πᾶϲι)` |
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
| `gs-0560` | 1 | PHerc. 1021 Cr. 1 col. 2 | `ὀπίϲω β̅ Νεάνθηϲ δὲ Φιλίϲκου φηϲὶν ἀκηκοέναι τοῦ Α*.*γινητου" ...` | `ι` | `Αἰγγινήτου` | `gold_mismatch_vs_word (ι vs Αἰγγινήτου)` |
| `gs-0565` | 1 | PHerc. 1021 Cr. 1 col. 3 | `μ̣αθ*.*ντων δὲ τῶν Λακώνων, ὅτι ϲυνεάλωκε, ϲπευδόντων λαβεῖν ἐ...` | `α` | `μάθοντων` | `gold_mismatch_vs_word (α vs μάθοντων)` |
| `gs-0571` | 2 | PHerc. 1021 Cr. 1 col. 3 | `ἀϲτρόλογοϲ ἐξηγεῖτ᾿ αὐτῶι γεγονὼϲ ἀναγραφεὺϲ τοῦ Πλάτωνοϲ καὶ ...` | `αιον` | `Χαλδαῖον` | `prefix_boundary_duplication (χαλδα + αιον)` |
| `gs-0583` | 3 | PHerc. 1021 Cr. 2 col. 6 | `ὀπίϲ Ϲπεύϲιπποϲ μ͙ὲν οὖν παρ’ αὐτοῦ Πλατων*...*αβων διεδέξατο ...` | `οϲ λα` | `Πλάτωνοϲ λαβὼν` | `suffix_boundary_duplication (οϲ λα + αβων)` |
| `gs-0606` | 2 | PHerc. 1021 Cr. 2 col. 8 | `ἔνιοι δ᾿ ἀπειρότερόν φαϲιν ἀναϲτραφῆναι τὸν Ξενοκράτην κατὰ τὴ...` | `ων` | `τῶν` | `suffix_boundary_duplication (ων + ν)` |
| `gs-0607` | 2 | PHerc. 1021 Cr. 2 col. 8 | `ἔνιοι δ᾿ ἀπειρότερόν φαϲιν ἀναϲτραφῆναι τὸν Ξενοκράτην κατὰ τὴ...` | `τιπρα` | `Ἀντιπάτρου` | `gold_mismatch_vs_word (τιπρα vs Ἀντιπάτρου)` |
| `gs-0659` | 2 | PHerc. 1021 Cr. 3 col. 11 | `κατὰ τὸν γενόμενον τοῖϲ πολίταιϲ αὐτοῦ πόλεμον τὸν ῾Υπεραϲιακό...` | `υ` | `φηϲιν` | `gold_mismatch_vs_word (υ vs φηϲιν)` |
| `gs-0695` | 2 | PHerc. 1021 Cr. 4 col. 17 | `καίτοι τοῦ Μοιρέου διὰ τὸ ῥητορικῆϲ ἀγωγῆϲ ὑπερέχον ἀντιπράττο...` | `ομ` | `ὁμομητρίων` | `gold_mismatch_vs_word (ομ vs ὁμομητρίων)` |
| `gs-0708` | 3 | PHerc. 1021 Cr. 7 col. 33 | `ἐξεργαϲάμενοϲ δὲ καὶ πολλὰ καὶ καλλιλογήϲαϲ τὸ δόξαν οὐκ εὐλόγ...` | `ϲ μετα` | `τὰϲ μεταπτώϲειϲ` | `suffix_boundary_duplication (ϲ μετα + απτωσεισ)` |
| `gs-0710` | 1 | PHerc. 1021 Cr. 7 col. 33 | `καὶ τὸ πέραϲ ἐντῆι *..*ϲοποταμιαι Λευκίωι Λευκόλλωι προϲκαρτερ...` | `μ` | `Μεϲοποταμίαι` | `gold_mismatch_vs_word (μ vs Μεϲοποταμίαι)` |
| `gs-0713` | 1 | PHerc. 1021 Cr. 1 col. X | `εἰκοϲιεπτὰ ἀπῆρεν εἰϲ *..*ικελιαν καὶ Ἰταλίαν εἰϲ τοὺϲ Πυθαγορ...` | `ϲι` | `ϲικελίαν` | `suffix_boundary_duplication (ϲι + ικελιαν)` |
| `gs-0729` | 3 | PHerc. 1021 Cr. 2 col. V | `τότε δὲ καὶ μαλ*....*ι διὰ τὴν Πλάτωνοϲ τελευτὴν ἐπιϲπεύϲαντοϲ` | `λον τι` | `μᾶλλόν τι` | `suffix_boundary_duplication (λον τι + ι)` |
| `gs-0732` | 2 | PHerc. 1021 Cr. 2 col. V | `παραγενομένοιϲ δ’ αὐτοῖϲ τά τε ἄλλα πάντα ἐπ*....* κοινὰ καὶ π...` | `οηιϲε` | `ἐποίηϲε` | `gold_mismatch_vs_word (οηιϲε vs ἐποίηϲε)` |
| `gs-0753` | 3 | PHerc. 1390 Col. 5 /908 | `δῆλον γὰρ ὡϲ εὐθυτενῶϲ μὲν κείμενοϲ ὁ πόροϲ τὴν πᾶϲαν ἢ τὴν πλ...` | `ιϲτην δυν` | `πλείϲτην δυνήϲεται` | `prefix_boundary_duplication (πλει + ιϲτην δυν)` |
| `gs-0775` | 1 | PHerc. 1390 Col. 8 /908 | `ὥϲτ’ ἀπὸ ταύτηϲ τῆϲ παραλλαγῆϲ τὴν διαφορὰν γείνεϲθαι τῶν μεγά...` | `ο` | `ἀπολτελεϲμάτων` | `gold_mismatch_vs_word (ο vs ἀπολτελεϲμάτων)` |
| `gs-0778` | 2 | PHerc. 1390 Col. 8 /980 | `παρὰ τὸ φθι*..*αϲ ἤδη περιέχεϲθαι φύϲειϲ ὡϲανεὶ ἢ ξηρότητι ἢ ἐ...` | `ϲι` | `φθιϲικὰϲ` | `gold_mismatch_vs_word (ϲι vs φθιϲικὰϲ)` |
| `gs-0779` | 1 | PHerc. 1390 Col. 8 /980 | `παρὰ τὸ φθιϲικὰϲ ηδ*.*η περιέχεϲθαι φύϲειϲ ὡϲανεὶ ἢ ξηρότητι ἢ...` | `η` | `ἤδη` | `suffix_boundary_duplication (η + η)` |
| `gs-0781` | — | PHerc. 1390 Col. 8 /980 | `παρὰ τὸ φθιϲικὰϲ ἤδη περιέχεϲθαι φύϲειϲ *...*νει ἢ ξηρότητι ἢ ...` | `ωϲα` | `ὡϲανεὶ` | `missing_difficulty` |
| `gs-0782` | — | PHerc. 1390 Col. 8 /980 | `παρὰ τὸ φθιϲικὰϲ ἤδη περιέχεϲθαι φύϲειϲ ὡϲανεὶ ἢ ξη*....*τι ἢ ...` | `ηροτη` | `ξηρότητι` | `prefix_boundary_duplication (ξη + ηροτη)` |
| `gs-0790` | 2 | PHerc. 1390 Col. 9 /980 | `τούτωι γὰρ δὴ τῶι τρόπωι καὶ ἐκπορεύματα μηδὲ ἔϲται μεγάλ’ αὔξ...` | `ων` | `τῶν` | `suffix_boundary_duplication (ων + ν)` |
| `gs-0795` | 3 | PHerc. 1506 Fr. 10 | `Δῆλον δ’ ὅτι τὸν λόγον εὑρήϲομεν οὐκ ἄλλον ὄντα τῇ δυνάμει τῶι...` | `ωι ο` | `τοιούτωι ϲοφὸϲ` | `gold_mismatch_vs_word (ωι ο vs τοιούτωι ϲοφὸϲ)` |
| `gs-0800` | 3 | PHerc. 1506 Col. 3 | `Μετὰ δὲ ταῦτα λίαν ἐπε*.........*πιϲτον· «Ὁρῶνται οἱ ἔχοντεϲ π...` | `νηνηκται α` | `ἐπενήνεκται ἄπιϲτον` | `gold_mismatch_vs_word (νηνηκται α vs ἐπενήνεκται ἄπιϲτον)` |
| `gs-0804` | 3 | PHerc. 1506 Col. 3 | `*.........*ον καὶ πολλὰϲ ἀϲχολίαϲ καὶ κακοπαθίαϲ ὑπομεμενήκαϲι...` | `αι γαρ πον` | `Καὶ γὰρ πόνον` | `missing_prefix_in_gold (αι γαρ πον vs Καὶ γὰρ πόνον)` |
| `gs-0818` | 3 | PHerc. 1506 Col. 13 | `Οὐ μέντοι γε λαλίϲτερον οὐδεὶϲ ἐρεῖ τῶν νῦν ἀπὸ τῆϲ ϲοφιϲτι*.....` | `κηϲ πρε` | `ϲοφιϲτικῆν πρεϲβευόντων` | `gold_mismatch_vs_word (κηϲ πρε vs ϲοφιϲτικῆν πρεϲβευόντων)` |
| `gs-0822` | 3 | PHerc. 1506 Col. 13 | `Οὐ μέντοι γε λαλίϲτερον οὐδεὶϲ ἐρεῖ τῶν νῦν ἀπὸ τῆϲ ϲοφιϲτικῆν...` | `των ατρι` | `τῶν Ἀτριδῶν` | `prefix_boundary_duplication (τ + των ατρι)` |
| `gs-0829` | 3 | PHerc. 1506 Col. 16 | `Ἀλλ’ εἰ δύνανται συλλῦσαι πόλεις καὶ συμμαχ*......*ησαι, γνωρί...` | `χιαϲ πο` | `ϲυμμαχίαϲ ποιῆϲαι` | `gold_mismatch_vs_word (χιαϲ πο vs ϲυμμαχίαϲ ποιῆϲαι)` |
| `gs-0830` | 3 | PHerc. 1506 Col. 16 | `Ἀλλ’ εἰ δύνανται συλλῦσαι πόλεις καὶ συμμαχίας ποιῆσαι, γνωρίμ...` | `ζουϲα μελ` | `ϲταϲιαζούϲαϲ μέλλουϲιν` | `gold_mismatch_vs_word (ζουϲα μελ vs ϲταϲιαζούϲαϲ μέλλουϲιν)` |
| `gs-0834` | 3 | PHerc. 1506 Col. 16 | `τ*........*ηϲ ἐστιν ἐνπειρίας ἕνα πρὸς ἕνα οἰκειῶσαι καὶ πλήθη...` | `τηϲ γαρ αυτ` | `τῆϲ γὰρ αὐτῆϲ` | `prefix_boundary_duplication (τ + τηϲ γαρ αυτ)` |
| `gs-0836` | 3 | PHerc. 1506 Col. 16 | `τῆς γὰρ αὐτῆς ἐστιν ἐνπειρίας ἕνα πρὸς ἕνα οἰκειῶσαι κ*..........` | `ι πληθη` | `καὶ πλήθη` | `gold_mismatch_vs_word (ι πληθη vs καὶ πλήθη)` |
| `gs-0846` | 3 | PHerc. 1506 Col. 20 | `Πολλοὶ γάρ, λέγεις, εἰ μὴ πάντες εἰσὶν ἄθλιοι, χρηστὸς δ’ οὐδὲ...` | `ϲ αλλαϲ` | `τὰϲ ἄλλαϲ` | `suffix_boundary_duplication (ϲ αλλαϲ + σ)` |
| `gs-0848` | 3 | PHerc. 1506 Col. 20 | `Πολλοὶ γάρ, λέγεις, εἰ μὴ πάντες εἰσὶν ἄθλιοι, χρηστὸς δ’ οὐδὲ...` | `ν μη τι δη` | `ἔχων μὴ τι δὴ` | `suffix_boundary_duplication (ν μη τι δη + η)` |
| `gs-0855` | 3 | PHerc. 1506 Col. 21 | `Περικλῆς τοίνυν, ὃν ἔφη ἀνεκτότατον γεγονέναι τῶν ἄλλων ῥητορ*...` | `ρων και αναξ` | `ῥητορῶν καὶ Ἀναξαγόρου` | `prefix_boundary_duplication (ρητορ + ρων και αναξ)` |
| `gs-0857` | 3 | PHerc. 1506 Col. 21 | `Περικλῆς τοίνυν, ὃν ἔφη ἀνεκτότατον γεγονέναι τῶν ἄλλων ῥητόρω...` | `λοϲοφων οιϲ` | `φιλοϲόφων οἶϲ` | `prefix_boundary_duplication (φιλ + λοϲοφων οιϲ)` |
| `gs-0860` | 3 | PHerc. 1506 Col. 22 | `Ἀλλ’ οὖν ἂν Περικλῆν μὴ λέγωμεν ἀ*............*ην, οὐκ οἶδα, τ...` | `νεκτον πολειτ` | `ἀνεικτὸν πολείτην` | `gold_mismatch_vs_word (νεκτον πολειτ vs ἀνεικτὸν πολείτην)` |
| `gs-0862` | 3 | PHerc. 1506 Col. 22 | `Ἀλλ’ οὖν ἂν Περικλῆν μὴ λέγωμεν ἀνεκτὸν πολείτην, οὐκ οιδ*...*...` | `α τι` | `οἶδα τιίνα` | `gold_mismatch_vs_word (α τι vs οἶδα τιίνα)` |
| `gs-0873` | 3 | PHerc. 1506 Col. 34 | `Εἰ δὲ λέγονται ῥήτορες καὶ ὅσοι περὶ Μᾶτριν ἦσαν, ὡς ἔλεγεν, ο...` | `ου ωϲ καν` | `θἀτέρου, ὡς κἂν` | `suffix_boundary_duplication (ου ωϲ καν + ν)` |
| `gs-0885` | 3 | PHerc. 1014 Col. 65 | `ἐπιφέρει ὡς τόθ’ ἕκαστος τὸν αυτ*...*υμον νουθετεῖ καὶ μεταμελ...` | `του θ` | `αὑτοῦ θυμὸν` | `prefix_boundary_duplication (αυτ + του θ)` |
| `gs-0900` | 3 | PHerc. 1014 Col. 36 | `λέξις ἰδίως δὲ φωνὴ ἔναρθρο*.....*ν.` | `ϲ εστιν` | `ἔναρθρός ἐστιν` | `suffix_boundary_duplication (ϲ εστιν + ν)` |
| `gs-0906` | 3 | PHerc. 1014 Col. 40 | `τὸ γὰρ μ*.............*ων συνδέσμων συμπλεκτικῶν εἰς τὸ ἀσύνδετον` | `εταβαινειν εκ των` | `μεταβαίνειν ἐκ τῶν` | `gold_mismatch_vs_word (εταβαινειν εκ των vs μεταβαίνειν ἐκ τῶν)` |
| `gs-0911` | 3 | PHerc. 1014 Col. 32 | `ἐπίπονα κ*.....*ασκευαστα λέγοντες` | `και κατ` | `καὶ καταϲκευαϲτά` | `prefix_boundary_duplication (κ + και κατ)` |
| `gs-0912` | 3 | PHerc. 1014 Col. 36 | `καὶ πῶς λε*.....*ηματα αὐτά, ὡς ἂν οὐ βλέπων ὅτι λέξις κοινῶς ...` | `γει πι` | `λέγει ποιήματα` | `gold_mismatch_vs_word (γει πι vs λέγει ποιήματα)` |
| `gs-0921` | 1 | PHerc. 1014 Col. 55 | `καὶ τὴν ἀλήθηαν τοῦ λεχθέντος ὑφ’ ἡμῶν ῥάιδιόν ἐστιν συνιδεῖν ...` | `—` | `—` | `empty_gold` |

## 4. Casi Sanati Automaticamente al Caricamento

| ID | Diff. | Interventi applicati | Gold originale | Gold normalizzato |
| :--- | :---: | :--- | :--- | :--- |
| `gs-0017` | 2 | `bare_dots_converted` | `λλ` | `λλ` |
| `gs-0020` | 1 | `latin_homoglyph_fixed` | `i` | `ι` |
| `gs-0022` | 2 | `latin_homoglyph_fixed` | `ρθo` | `ρθο` |
| `gs-0034` | 2 | `editorial_brackets_cleaned` | `εχο` | `εχο` |
| `gs-0035` | 2 | `editorial_brackets_cleaned` | `απρα` | `απρα` |
| `gs-0040` | 2 | `editorial_brackets_cleaned` | `μυθοϲ` | `μυθοϲ` |
| `gs-0072` | 1 | `latin_homoglyph_fixed` | `o` | `ο` |
| `gs-0078` | 3 | `multi_lacuna_disambiguated` | `κ αν` | `κ αν` |
| `gs-0101` | 3 | `inline_gold_masked` | `α επεται` | `α επεται` |
| `gs-0105` | 3 | `fragment_latin_homoglyph_fixed` | `μαθειν τ` | `μαθειν τ` |
| `gs-0168` | 3 | `inline_gold_masked` | `ετι ν` | `ετι ν` |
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
| `gs-0374` | 2 | `multi_lacuna_disambiguated` | `ει` | `ει` |
| `gs-0389` | 2 | `fragment_latin_homoglyph_fixed` | `οθυ` | `οθυ` |
| `gs-0390` | 3 | `fragment_latin_homoglyph_fixed` | `εων φηϲιν` | `εων φηϲιν` |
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
| `gs-0480` | 1 | `fragment_latin_homoglyph_fixed` | `ι` | `ι` |
| `gs-0481` | 2 | `fragment_latin_homoglyph_fixed` | `ϲ` | `ϲ` |
| `gs-0491` | 1 | `fragment_latin_homoglyph_fixed` | `τ` | `τ` |
| `gs-0492` | 2 | `fragment_latin_homoglyph_fixed` | `οει` | `οει` |
| `gs-0559` | 2 | `fragment_latin_homoglyph_fixed` | `ου` | `ου` |
| `gs-0560` | 1 | `fragment_latin_homoglyph_fixed` | `ι` | `ι` |
| `gs-0561` | 2 | `fragment_latin_homoglyph_fixed` | `ων` | `ων` |
| `gs-0562` | 2 | `fragment_latin_homoglyph_fixed` | `εκ` | `εκ` |
| `gs-0563` | 1 | `fragment_latin_homoglyph_fixed` | `ο` | `ο` |
| `gs-0564` | 2 | `fragment_latin_homoglyph_fixed` | `λατυ` | `λατυ` |
| `gs-0619` | 2 | `fragment_latin_homoglyph_fixed` | `η` | `η` |
| `gs-0622` | 2 | `fragment_latin_homoglyph_fixed` | `λ` | `λ` |
| `gs-0641` | 2 | `fragment_latin_homoglyph_fixed` | `ηι` | `ηι` |
| `gs-0642` | 2 | `fragment_latin_homoglyph_fixed` | `αι` | `αι` |
| `gs-0643` | 1 | `fragment_latin_homoglyph_fixed` | `ε` | `ε` |
| `gs-0644` | 2 | `fragment_latin_homoglyph_fixed` | `ων` | `ων` |
| `gs-0645` | 2 | `fragment_latin_homoglyph_fixed` | `ο` | `ο` |
| `gs-0646` | 2 | `fragment_latin_homoglyph_fixed` | `ν` | `ν` |
| `gs-0647` | 2 | `fragment_latin_homoglyph_fixed` | `υκ` | `υκ` |
| `gs-0684` | 1 | `latin_homoglyph_fixed` | `o` | `ο` |
| `gs-0737` | 1 | `fragment_latin_homoglyph_fixed` | `κ` | `κ` |
| `gs-0750` | 1 | `latin_homoglyph_fixed` | `u` | `υ` |
| `gs-0920` | 1 | `latin_homoglyph_fixed` | `o` | `ο` |