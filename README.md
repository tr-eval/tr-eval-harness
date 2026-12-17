# tr-eval v0.1 — Turkish LLM Benchmark Harness

**tr-eval**, Türkçe LLM'ler için bağımsız, tekrarlanabilir ve lisansı doğrulanmış açık veri setlerinden oluşan bir benchmark'tır.
Site: https://tr-eval.org · İletişim: contact@tr-eval.org · Lisans: Apache-2.0

> 🇬🇧 English summary below.

## Türkçe

### Ne ölçer? (7 görev / 6 domain, 6.418 skorlanan item)

| Görev | HF veri seti (pinli SHA) | Skorlanan | Metrik | Domain |
|---|---|---|---|---|
| `tr_eval_gsm8k_tr` | BILGEM-AI/GSM8K-TR · test | 1.319 | sayı EM (CoT) | Matematik |
| `tr_eval_olympiad_tr` (5 alt görev) | ytu-ce-cosmos/tubitak-science-olympiad-tr · metin-tabanlı MCQ | 1.244 (1.259 − 15 few-shot) | acc, 3 alt-grup macro | Zor STEM |
| `tr_eval_arc_tr` | BILGEM-AI/ARC-Challenge-TR · test | 1.167 (1.172 − 5) | base: acc_norm · instruct: harf acc | Bilim MCQ |
| `tr_eval_belebele_tr` | facebook/belebele · tur_Latn · **0-shot** | 900 | acc | Okuma |
| `tr_eval_xquad_tr` | google/xquad · xquad.tr | 1.187 (1.190 − 3) | token-F1 (+EM) | Okuma |
| `tr_eval_humanevalplus_tr` | DogukanUrker/HumanEvalPlus-TR | 164 | pass@1 (base+plus) | Kod |
| `tr_eval_bilmecebench_tr` | selimc/bilmecebench | 437 (442 − 5) | EM (TR casefold) + ASCII-fold | Kültür/Dil |

Sürüm pinleri `src/tr_eval/constants.py` ve `datasets.lock.json` içinde. Grup görevleri: `tr_eval_v0_1` (Base) ve `tr_eval_v0_1_instruct` (Instruct).

### İzler
- **Base:** chat şablonu yok, düz `Soru: … Cevap:` formatı, görev başına açık stop dizileri, few-shot (GSM8K 8, ARC 5, Olimpiyat 3, XQuAD 3, Bilmece 5; Belebele/HE+ 0).
- **Instruct:** `--apply_chat_template` + pinli sistem promptu (`Sen yardımsever bir asistansın. Soruları Türkçe, kısa ve doğru yanıtla.`), 0-shot, yalnızca model EOS'u; `--think off` varsayılandır.
- Decoding: greedy (temperature 0), seed `0,1234,1234,1234`, bf16, `max_model_len=8192`.

### Mimari
lm-evaluation-harness **0.4.13** yalnızca üretir/loglikelihood hesaplar ve `--log_samples` yazar. Puanlama tamamen bağımsız `tr-eval-score` ile yapılır:
- Türkçe normalizasyon (`İ→i`, `I→ı`, U+0307 temizliği, Unicode P*/S* noktalama silme).
- GSM8K sayı ayrıştırıcı: İngilizce binlik virgül (`2,125` → 2125) ile Türkçe ondalığı (`3,5` → 3.5) ayırt eder.
- **Format kapısı:** bir görevde, tamamlanan cevapların %90'ından azı okunabiliyorsa görev `format-failure` olarak işaretlenir ve TR-Eval skoru `null` döner (sessiz "math=0" hataları gizlenmez). GSM8K'da cevap yalnızca bir işaretle (`####`, `Cevap:`, `\boxed{}`) verilmişse veya çıktı tek bir sayıysa çıkarılabilir sayılır. Token sınırında kesilen okunamaz cevaplar (çoğu tekrar döngüsü) yanlış sayılır ama bu oranı düşürmez; sayıları `truncated_unparsed`, tekrar döngüsüne giren cevapların oranı `loop_rate` alanındadır. Cevapların %50'sinden fazlası döngüye girmeden, cevap vermeden kesilmişse görev `token-limit` olarak işaretlenir ve skor yine `null` döner (`limit_failures`); %90'ından fazlası döngüye girip cevap vermemişse kurulum büyük olasılıkla bozuktur, görev `loop-limit` olur. Kesilen çoktan seçmeli cevaplarda yalnızca açıkça belirtilen cevap okunur. Kesilme, `meta.json`'daki modelin tokenizer'ıyla saptanır; tokenizer yüklenemezse bu cevaplar da format hatası sayılır ve bu alanlar `null` olur.
- **Kesilen sorular:** soru + cevap sınırı modelin bağlamına (`max_model_len`) sığmazsa lm-eval sorunun başını keser. Bu soruların sayısı `summary.json`'da `context_truncated` alanındadır (toplam ve görev başına; ölçülemediyse `null`). v0.1'de yalnızca ölçülür.
- **Tamlık kapısı:** eksik item (ör. `--limit`) veya hatayla biten koşuda TR-Eval skoru `null` döner; `incomplete_tasks` eksikleri listeler. Farklı koşu/izlerin örnekleri tek skorda birleştirilmez; `--strict` skor `null` ise 2 ile çıkar.
- XQuAD'da sıfırdan ona kadar sayı sözcükleri rakamla eşit sayılır (`dört kişi` = `4 kişi`); `on bir` gibi büyük sayılar ve sondaki `altı`/`yedi` (`masanın altı`) çevrilmez. Puanlanan metin, son `Cevap:` ifadesinden sonraki ilk satırdır (yoksa çıktının ilk satırı); altında metin olan ve `:` ile biten giriş satırları (`Bağlamdaki bilgiye göre:`) atlanır. Standart SQuAD F1 bu adımları yapmaz.
- Şans-düzeltmeli skor `(acc − c)/(1 − c)`, `c = ortalama(1/k_i)`; 6 domain eşit ağırlık; TR-Eval = 100 × ortalama.
- Eşleştirilmiş (paired), Olimpiyat'ta tabakalı **bootstrap %95 CI** (sürüm tabloları B=10.000, seed=42 ile, `--bootstrap 10000`; CLI varsayılanı hızlı kontroller için 1.000).
- HumanEval+-TR kodu ayrı süreçte (rlimit + timeout 10 sn) koşar; yalnızca `--allow-code-exec` ile.

### Kurulum ve kullanım
```bash
pip install -e ".[vllm,hf]"          # lm-eval==0.4.13, vllm==0.35.0
tr-eval-run --model-id Qwen/Qwen3-8B-Base --track base --limit 25 --output-dir out/qwen3-8b-base/base
tr-eval-score --samples-dir out/qwen3-8b-base/base --allow-code-exec
# Instruct (--think off varsayılandır; on düşünmeyi açar, auto şablona bırakır; seçim meta.json'a `think` olarak yazılır).
# --think on için görev sınırları kısadır: tasks/ klasörünü kopyala, max_gen_toks değerlerini büyüt, --tasks-dir ile ver.
tr-eval-run --model-id Qwen/Qwen3-8B --track instruct
```
Çıktılar: `scored/summary.json` ve `scored/predictions.parquet` (HF `tr-eval/results-v0.1` şemasına uygun).

Colab (A100/H100 80GB): `notebooks/colab_smoke_test.ipynb`.

### Sonuçları yeniden üretme
v0.1 tablosundaki koşular tek bir RTX PRO 6000 (96 GB, Colab G4) üzerinde, aşağıdaki ayarlarla yapıldı. 8–9B modeller için 40 GB GPU yeterlidir; 12B modeller için 80 GB veya üstü önerilir.

```bash
git clone --branch v0.1.3 https://github.com/tr-eval/tr-eval-harness.git && cd tr-eval-harness
pip install -e ".[vllm,hf]"
export HF_TOKEN=...                  # gated: Llama, Gemma, Bilge

MODEL=Qwen/Qwen3-8B; TRACK=instruct; REV=b968826d9c46dd6066d109eabc6255188de91218
OUT=out/${MODEL//\//__}/$TRACK
tr-eval-run --model-id $MODEL --track $TRACK --revision $REV --output-dir $OUT \
  --extra-model-args 'attention_config={"backend":"TRITON_ATTN"}'
tr-eval-score --samples-dir $OUT --allow-code-exec --bootstrap 10000 --seed 42
```

- `gemma-3` modellerinde `--extra-model-args` sonuna `,limit_mm_per_prompt={"image":0}` ekle (görevler yalnızca metin).
- `TRITON_ATTN`, vLLM 0.35.0'ın hazır FlashAttention'ı Colab G4 sürücüsünde çöktüğü için seçildi; tüm koşularda aynıdır.
- `--allow-code-exec` modelin yazdığı kodu çalıştırır: yalnızca Colab gibi atılabilir bir ortamda kullan.
- Skorun geçerli olması için çıktıda `complete=True` ve `valid=True` olmalı. Decoding greedy olsa da GPU ve vLLM çekirdekleri birkaç cevabı değiştirebilir; skor tam aynı çıkmayabilir.
- Cevaplar v0.1.2 ile üretildi, v0.1.3 ile yeniden puanlandı. İki sürüm aynı cevapları üretir, yalnızca puanlama farklıdır.

| Model | Track | Revision |
|---|---|---|
| [`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base) | base | `80a1afcddd45b33cebad7924d3233316d33dde88` |
| [`Qwen/Qwen3-8B-Base`](https://huggingface.co/Qwen/Qwen3-8B-Base) | base | `49e3418fbbbca6ecbdf9608b4d22e5a407081db4` |
| [`google/gemma-3-12b-pt`](https://huggingface.co/google/gemma-3-12b-pt) | base | `295efb63d01a7017928f273a94ebb86105c9526f` |
| [`meta-llama/Llama-3.1-8B`](https://huggingface.co/meta-llama/Llama-3.1-8B) | base | `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` |
| [`vngrs/Kumru-2B-Base`](https://huggingface.co/vngrs/Kumru-2B-Base) | base | `55711ea224e4bf5d4e11a4baf79130ae73785ece` |
| [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) | instruct | `b968826d9c46dd6066d109eabc6255188de91218` |
| [`Trendyol/Trendyol-LLM-8B-T1`](https://huggingface.co/Trendyol/Trendyol-LLM-8B-T1) | instruct | `1aeda7229465d71662aacd26e6c6e8f167f683a7` |
| [`google/gemma-3-12b-it`](https://huggingface.co/google/gemma-3-12b-it) | instruct | `96b6f1eccf38110c56df3a15bffe176da04bfd80` |
| [`meta-llama/Llama-3.1-8B-Instruct`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | instruct | `0e9e39f249a16976918f6564b8830bc894c89659` |

### Geliştirme
```bash
pip install -e ".[dev]"
pytest -q                            # GPU/ağ gerekmez
python tools/gen_tasks.py            # tasks/*.yaml yeniden üretimi
python tools/build_notebook.py       # notebook yeniden üretimi
python tools/verify_real_data.py     # pinli HF verisine karşı sayım + HE+ kanonik çözüm kontrolü (ağ gerekir)
```

> **v0.1 kapsam notu:** 7 görevin 5'i lisansı doğrulanmış Türkçe çeviridir; Base `olympiad_tr` 0-CoT `multiple_choice`, Instruct ise varsayılan olarak non-thinking (`--think off`) izidir.

## English

tr-eval v0.1 is an independent Turkish LLM benchmark: 7 tasks / 6 equally weighted domains, 6,418 scored items from license-verified open datasets, with separate **Base** (no chat template, explicit stop sequences, few-shot) and **Instruct** (`--apply_chat_template` + pinned Turkish system prompt, 0-shot) tracks.

- **Engine:** lm-evaluation-harness 0.4.13 (+ vLLM 0.35.0) generates and logs samples; `tr-eval-score` scores them independently.
- **Scoring:** Turkish-aware casefolding, English-thousands vs Turkish-decimal number parsing, per-item chance baseline (1/k_i; ARC has 3/4/5-choice items and 22 numeric answer keys), format gate (<90% of finished answers readable ⇒ format-failure, overall score withheld; unreadable answers cut off at the token limit, mostly repetition loops, count as wrong but not as format failures, and are reported as `truncated_unparsed`, with the share of looping answers in `loop_rate`; if over 50% of a task's answers are cut off before an answer without looping, the score is withheld as `token-limit`, and as `loop-limit` if over 90% loop without an answer, which points to a broken setup; in cut-off multiple-choice answers only an explicitly stated answer is read; this needs the model's tokenizer, otherwise they count as format failures; a GSM8K answer counts as parsed only after `####`, `Cevap:` or `\boxed{}`, or as a bare number), completeness gate (missing items or a failed run ⇒ overall score withheld), chance-normalized macro over 6 domains, paired stratified bootstrap 95% CI (B=10,000, seed=42 for release tables via `--bootstrap 10000`; the CLI default of 1,000 is for quick checks).
- **XQuAD:** number words from zero to ten match digits (`dört kişi` = `4 kişi`; larger numbers such as `on bir` and a final `altı`/`yedi`, as in `masanın altı`, are not converted). The scored text is the first line after the last `Cevap:`, or the first line of the output; introduction lines that end with `:` and have text below them (`Bağlamdaki bilgiye göre:`) are skipped. Standard SQuAD F1 does none of this.
- **Cut prompts:** if prompt + answer limit does not fit in the context (`max_model_len`), lm-eval drops the beginning of the prompt. `context_truncated` in `summary.json` counts these prompts (total and per task; `null` if not measured). v0.1 only measures this.
- **Leakage:** Belebele is 0-shot (upstream lm-eval YAML draws few-shot from the test split); few-shot pools are excluded from scoring so both tracks score identical items.
- **Outputs:** `summary.json` + `predictions.parquet`, ready for the `tr-eval/results-v0.1` HF dataset.
- **v0.1 scope note:** 5 of 7 tasks are license-verified Turkish translations; Base `olympiad_tr` uses 0-CoT `multiple_choice`, and Instruct defaults to non-thinking (`--think off`).

### Reproducing the results
The runs in the v0.1 table used one RTX PRO 6000 (96 GB, Colab G4) and the commands and model revisions in [Sonuçları yeniden üretme](#sonuçları-yeniden-üretme). 8–9B models fit on a 40 GB GPU; use 80 GB or more for 12B models.

- For `gemma-3` models, append `,limit_mm_per_prompt={"image":0}` to `--extra-model-args` (the tasks are text only).
- `TRITON_ATTN` is set because the prebuilt FlashAttention in vLLM 0.35.0 crashes with the Colab G4 driver. All runs use it.
- `--allow-code-exec` runs code written by the model: use it only in a disposable environment such as Colab.
- A score counts only with `complete=True` and `valid=True`. Decoding is greedy, but the GPU and vLLM kernels can still change a few answers, so your score may differ slightly.
- The answers were generated with v0.1.2 and scored again with v0.1.3. Both versions generate the same way; only the scoring differs.

Model licenses apply to published outputs (e.g. "Built with Bilge — https://bilge.gov.tr/license" for Bilge results). Contact: contact@tr-eval.org.

## Veri seti lisansları ve atıf / Dataset licenses and credits

Bu depo veri seti içermez; veriler pinli sürümleriyle Hugging Face'ten indirilir. Apache-2.0 lisansı yalnızca bu deponun kodunu kapsar.

This repo contains no dataset files; they are downloaded from Hugging Face at pinned revisions. Apache-2.0 covers only the code in this repo.

| Veri seti / Dataset | Lisans / License | Kaynak / Based on |
|---|---|---|
| [BILGEM-AI/GSM8K-TR](https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR) | MIT | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (OpenAI) |
| [BILGEM-AI/ARC-Challenge-TR](https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR) | CC-BY-SA-4.0 | [ARC](https://huggingface.co/datasets/allenai/ai2_arc) (AI2) |
| [ytu-ce-cosmos/tubitak-science-olympiad-tr](https://huggingface.co/datasets/ytu-ce-cosmos/tubitak-science-olympiad-tr) | CC-BY-4.0 | TÜBİTAK Bilim Olimpiyatları |
| [facebook/belebele](https://huggingface.co/datasets/facebook/belebele) | CC-BY-SA-4.0 | FLORES-200 (Meta) |
| [google/xquad](https://huggingface.co/datasets/google/xquad) | CC-BY-SA-4.0 | SQuAD v1.1 |
| [DogukanUrker/HumanEvalPlus-TR](https://huggingface.co/datasets/DogukanUrker/HumanEvalPlus-TR) | Apache-2.0 | [HumanEval](https://github.com/openai/human-eval) (OpenAI, MIT), [EvalPlus](https://github.com/evalplus/evalplus) (Apache-2.0) |
| [selimc/bilmecebench](https://huggingface.co/datasets/selimc/bilmecebench) | MIT | Geleneksel Türk bilmeceleri / traditional Turkish riddles |

**Çıktıları yayınlarken:** `predictions.parquet` ve `samples_*.jsonl` soruları ve cevapları içerir; paylaşıldığında yukarıdaki lisans ve atıf koşulları geçerlidir (CC-BY-SA bölümleri aynı lisansla). GSM8K-TR ve ARC-Challenge-TR sahipleri verinin eğitimde kullanılmamasını rica eder; herkese açık paylaşım için `summary.json` yeterlidir.

**When publishing outputs:** `predictions.parquet` and `samples_*.jsonl` contain questions and answers, so the licenses and credits above apply when you share them (CC-BY-SA parts under the same license). The GSM8K-TR and ARC-Challenge-TR authors ask that their data not be used for training; for public sharing, prefer `summary.json`.
