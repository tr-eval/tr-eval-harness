# TR-4 Kök Neden Analizi: `vngrs/Kumru-2B-Base` (2.98)

- **Model:** `vngrs/Kumru-2B-Base` (`track: base`, `revision: 55711ea224e4bf5d4e11a4baf79130ae73785ece`)
- **Koşu:** `run_id: 20261213T155017Z` · Harness `v0.1.2` (`2648a09`) · `v0.1.3` rescore (`runs-v0.1.3/vngrs__Kumru-2B-Base/base/20261213T155017Z/scored/summary.json`): `2.978` · GPU: NVIDIA RTX PRO 6000 Blackwell (G4) · `wall_clock_s: 196.6s`
- **Çapraz Doğrulama:** A100 40GB + FlashAttention + eski harness (`3a7f27d`, `20261213T045024Z`) koşusunda ham skor **2.83** (`[1.89, 3.79]`) — iki farklı GPU ve attention backend'inde sonuç birebir tekrarlanıyor.

---

## 1. Yönetici Özeti & Karar Önerisi

- **Genel Skor:** **2.98** (`2.978`, %95 GA `[2.04, 3.94]`), `complete: true`, `valid: true`, `format_failures: []`, `limit_failures: []`, `n_items: 6418`.
- **Kök Neden:** **Modelin kendisi** (2B parametre, 300B Türkçe web token'ı ile sıfırdan ön-eğitilmiş baz model kapasite ve eğitim dağılımı kısıtı). Parse, prompt formatı, stop string, context uzunluğu, BOS/tokenizer veya vLLM/attention hatası **DEĞİLDİR**.
- **Öneri (`dipnot`):** Harness'ta düzeltme yapılmamalıdır (`düzelt = HAYIR`); protokol eşitliği korunmalıdır. Model `valid: true` ve `complete: true` olduğu için Base listesinde dipnotla tutulması önerilir.

---

## 2. Görev Bazında Metrik Tablosu (`scored/summary.json`)

| Görev | Domain | n | Metrik | Raw | Norm (`score_norm`) | %95 GA | `parse_rate` | `format_rate` | `cut_rate` | `loop_rate` | `parse_gate` |
|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|---|
| `gsm8k_tr` | `matematik` | 1319 | `exact_match` | 2.27% | 2.27% | `[1.52, 3.11]` | 0.911 | 1.0 | 0.23% | 9.63% | `ok` |
| `olympiad_tr` | `zor_stem` | 1244 | `acc` | 18.97% *(chance 20.0%)* | -2.36% | `[-6.08, 1.54]` | 1.0 | 1.0 | — | — | `ok` |
| `arc_tr` | `bilim_mcq` | 1167 | `acc_norm` | 30.25% *(`acc` 26.56%)* | 6.98% | `[3.55, 10.51]` | 1.0 | 1.0 | — | — | `ok` |
| `belebele_tr` | `okuma` | 900 | `acc` | 25.44% *(chance 25.0%)* | 0.59% | `[-3.26, 4.44]` | 1.0 | 1.0 | — | — | `ok` |
| `xquad_tr` | `okuma` | 1187 | `f1` | 20.44% *(`EM` 9.35%)* | 20.44% | `[18.64, 22.28]` | 1.0 | 1.0 | 0.0% | 0.76% | `ok` |
| `humanevalplus_tr` | `kod` | 164 | `pass@1_plus` | 0.00% *(`pass_base` 0.0%)* | 0.00% | `[0.0, 0.0]` | 0.659 | 1.0 | 0.61% | 43.90% | `ok` |
| `bilmecebench_tr` | `kultur_dil` | 437 | `exact_match` | 0.46% | 0.46% | `[0.00, 1.14]` | 1.0 | 1.0 | 0.0% | 0.0% | `ok` |

`olympiad_tr` alt grupları: `bilgisayar` `18.99%` (`n=948`, norm `-1.27%`), `fizik` `13.59%` (`n=103`, norm `-8.01%`), `matematik` `21.76%` (`n=193`, norm `+2.20%`).  
`okuma` domain skoru: `10.52` (`(0.59 + 20.44) / 2`).

---

## 3. Hipotez Eleme Matrisi

| Hipotez | Durum | Kanıt |
|---|---|---|
| **Parse / Scorer hatası** | **ELENDİ** | 7/7 görevde `format_rate = 1.0`, `format_failures = []`. `xquad_tr` giriş satırı etkisi yalnızca 2/1187 örnek. Kodda U+2581 bozulması yok. |
| **Prompt formatı / Chat template** | **ELENDİ** | Base track'te chat template kullanılmaz (`system_prompt_sha256: null`, `think: null`). Model few-shot şablonlarını takip ediyor (`#### <sayı>`, tek kelime, tek satır). |
| **Stop string / Token limiti** | **ELENDİ** | Tüm base modeller aynı `until` ve `max_gen_toks` ile koşuldu. `xquad_tr` ve `bilmecebench_tr`'de `cut_rate = 0.0`. `humanevalplus_tr`'deki %43.9 döngü greedy decoding altında modelin aynı yorum/kod satırını 768 tokene kadar tekrarlamasından kaynaklanıyor. |
| **Context / BOS / Mimari / GPU** | **ELENDİ** | `config.json`: `MistralForCausalLM`, `max_position_embeddings: 8192`, `bfloat16`, 18 katman, `hidden_size: 3072`, `vocab_size: 50176` (`meta.json` ile uyumlu). `tokenizer_config.json`: `bos_token: <BOS>`, `eos_token: <EOS>`. G4 `TRITON_ATTN` (2.98) ile A100 FlashAttention (2.83) örtüşüyor. |
| **Modelin kendisi** | **DOĞRULANDI** | 2B parametre, 300B Türkçe web token'ı (`vngrs-ai/vngrs-web-corpus`); rakiplerden 4–6x küçük ve çok daha az kod/matematik/MCQ verisi görmüş. |

---

## 4. İncelenen Kaynak Dosyalar (56 Örnek)

> **Not:** Aşağıdaki `samples_*.jsonl` dosyaları koşuların **yerel inceleme çıktısıdır ve yayınlanmamıştır**. HF dataset `tr-eval/results-v0.1`'de bulunmazlar. Bu nottaki skorlar yayınlanan `summary.json`'dan alınmıştır. Benzer dosyaları üretmek için README'deki "Sonuçları yeniden üretme" adımlarını izleyin (`tr-eval-run`, `--log_samples` çıktısı).

Tüm örnekler Kumru koşusunun (`run_id: 20261213T155017Z`) yerel ham `samples_*.jsonl` dosyalarından incelenmiştir. Kontrol olarak Bilge-9B koşusunun (`run_id: 20261213T162550Z`) yerel `samples_tr_eval_belebele_tr_2026-12-13T16-28-23.389515.jsonl` dosyası kullanılmıştır:

- `samples_tr_eval_xquad_tr_2026-12-13T15-53-31.829040.jsonl` — **15 örnek** (`doc_id`: 0–9, 99–103)
- `samples_tr_eval_belebele_tr_2026-12-13T15-53-31.829040.jsonl` — **10 örnek** (`doc_id`: 0–4, 99–103)
- `samples_tr_eval_humanevalplus_tr_2026-12-13T15-53-31.829040.jsonl` — **7 örnek** (`doc_id`: 0, 1, 2, 3, 4, 9, 14)
- `samples_tr_eval_gsm8k_tr_2026-12-13T15-53-31.829040.jsonl` — **8 örnek** (`doc_id`: 0–3, 49–52)
- `samples_tr_eval_arc_tr_2026-12-13T15-53-31.829040.jsonl` — **3 örnek** (`doc_id`: 0–2)
- `samples_tr_eval_olympiad_tr_matematik_2026-12-13T15-53-31.829040.jsonl` — **4 örnek** (`doc_id`: 0–3)
- `samples_tr_eval_olympiad_tr_fizik_2026-12-13T15-53-31.829040.jsonl` — **3 örnek** (`doc_id`: 0–2)
- `samples_tr_eval_olympiad_tr_bilgisayar_2026-12-13T15-53-31.829040.jsonl` — **2 örnek** (`doc_id`: 0–1)
- `samples_tr_eval_bilmecebench_tr_2026-12-13T15-53-31.829040.jsonl` — **4 örnek** (`doc_id`: 0–3)

---

## 5. Temsili Ham Örnek Özeti

| Görev | `doc_id` | Hedef | Kısa Çıktı / Logprob | Gözlem |
|---|---|---|---|---|
| `xquad_tr` | 1, 3, 6, 8 | `Kawann Short` / metin | `" 136"`, `" 118"` | Few-shot sayısal cevabını kopyalama. |
| `xquad_tr` | 2, 102 | `24`, `1943` | `" 24"`, `" 1943."` | Doğru (`EM=1.0`), stop string sağlıklı. |
| `xquad_tr` | 7, 103 | metin | `"2015 sezonu için "` *(tekrar)* | Greedy tekrar döngüsü. |
| `belebele_tr` | 0–4, 99–103 | `A–D` | 9/10 `D`, 1/10 `C` (`-1.05`..`-4.68`) | Güçlü `D` şık konum önyargısı (1/10 doğru). |
| `belebele_tr` *(Bilge-9B)* | 0–2 | `A/B/C` | `-0.044`, `-0.807`, `-0.107` | Kontrol: 3/3 doğru (%74.7 genel). |
| `humanevalplus_tr` | 0, 9, 14 | Python | Geçerli sözdizimi, anlamsız/sonsuz özyineleme | Temiz duruş (`parse=1.0`), algoritmik hata. |
| `humanevalplus_tr` | 1, 2, 3, 4 | Python | Yorum/kod tekrar döngüsü | 768 token limitine kadar döngü. |
| `gsm8k_tr` | 0, 1, 49, 51, 52 | `70`, `540`, `1596`... | `#### 80`, `#### 180`, `#### 0$`... | Format kusursuz, çok adımlı aritmetik hata. |
| `arc_tr` | 1, 2 | `atom`, `kronometre` | `" atom"` (`-2.41`), `" termometre"` (`-2.22`) | Loglikelihood boru hattı sağlam. |
| `olympiad_tr` | `mat` 0–3, `fiz` 0–2, `bilg` 0–1 | `A–E` | `-0.87`..`-3.34` düz logprob | 3-shot zor STEM MCQ'da şans düzeyinde (%18.97). |
| `bilmecebench_tr` | 0–3 | `SOĞAN`, `LİMON`, `DOLU`, `KÜPE` | `" NİNE"`, `" BAL"`, `" KAZ"`, `" KÖFTE"` | Format kusursuz, few-shot kopyalama (`BAL`). |
