# Separacja mowy dwóch mówców na Libri2Mix (Conv-TasNet / DPRNN / SepFormer)

Repozytorium zawiera kompletny, jednospójny pipeline do treningu i ewaluacji modeli
do _blind speech separation_ (BSS) w wariancie z dwoma mówcami i tłem szumowym
(`Libri2Mix + WHAM`, wariant `sep_noisy`). Projekt powstał z myślą o jednym GPU
klasy konsumenckiej (rozwijany i testowany na `RTX 3060 Ti 8GB`), stąd nacisk na
konfigurowalne zużycie VRAM (mixed precision, gradient accumulation, cache
trimming) oraz możliwość bezpiecznego wstrzymania/wznowienia treningu.

Obsługiwane architektury separatora (wybierane przez `model.type` w configu):

| `model.type` | Implementacja                                         | Charakterystyka                                     |
| ------------ | ----------------------------------------------------- | --------------------------------------------------- |
| `convtasnet` | `asteroid.models.ConvTasNet`                          | najlżejszy, najszybszy trening, dobry baseline      |
| `dprnn`      | `asteroid.models.DPRNNTasNet`                         | dual-path RNN, lepsza jakość kosztem czasu treningu |
| `sepformer`  | `speechbrain.lobes.models.dual_path.SepformerWrapper` | transformer dual-path, najkosztowniejszy pamięciowo |

Wszystkie trzy modele współdzielą ten sam pipeline danych, tę samą funkcję straty
(permutation-invariant SI-SDR) oraz te same skrypty treningu/ewaluacji/inferencji —
zmiana architektury sprowadza się do podmiany pliku configu.

## Spis treści

1. [Struktura repozytorium](#1-struktura-repozytorium)
2. [Instalacja środowiska](#2-instalacja-środowiska)
3. [Przygotowanie danych (Libri2Mix + WHAM)](#3-przygotowanie-danych-libri2mix--wham)
4. [Pliki konfiguracyjne](#4-pliki-konfiguracyjne)
5. [Trening](#5-trening)
6. [Ewaluacja (SI-SNRi)](#6-ewaluacja-si-snri)
7. [Inferencja na pojedynczym pliku](#7-inferencja-na-pojedynczym-pliku)
8. [Wizualizacja: spektrogramy i przebiegi czasowe](#8-wizualizacja-spektrogramy-i-przebiegi-czasowe)
9. [Rozwiązywanie problemów](#9-rozwiązywanie-problemów)
10. [Możliwe rozszerzenia](#10-możliwe-rozszerzenia)

## 1) Struktura repozytorium

```text
configs/            pliki YAML z hiperparametrami (data / model / training)
data/manifests/     wygenerowane lokalnie manifesty CSV (nieśledzone przez git)
exp/                checkpointy, metryki i wykresy z treningu (nieśledzone przez git)
external/LibriMix/  oficjalne narzędzie do generowania Libri2Mix (klonowane osobno)
scripts/            punkty wejścia CLI: train / evaluate / infer / wizualizacje
src/bss/
  data/             dataset PyTorch z augmentacją (gain, SNR, loudness, szum)
  models/           wspólny builder modeli (Conv-TasNet, DPRNN, SepFormer)
  train/            pętla treningowa, checkpointing, early stopping
  viz/              spektrogramy i przebiegi czasowe do oceny jakościowej
```

Kod biblioteczny leży w `src/bss` (layout typu _src_), a wszystkie skrypty
wykonywalne w `scripts/` — dzięki temu `import bss...` działa identycznie
w skryptach, notebookach i w edytorze (patrz `python.analysis.extraPaths`
w `.vscode/settings.json`).

## 2) Instalacja środowiska

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Projekt był rozwijany pod Windows + PowerShell, ale nie korzysta z niczego
platformowo specyficznego poza generatorem danych (patrz sekcja 3), więc
uruchomienie treningu/ewaluacji na Linuksie wymaga jedynie odpowiedniej wersji
`torch`/`torchaudio` pod posiadane CUDA.

## 3) Przygotowanie danych (Libri2Mix + WHAM)

Pipeline zakłada wariant `sep_noisy`: dwóch mówców z LibriSpeech zmiksowanych
razem z szumem z WHAM. Zbiór generuje się oficjalnym narzędziem
[LibriMix](https://github.com/JorisCos/LibriMix), sklonowanym do
`external/LibriMix` (katalog jest celowo poza kontrolą wersji — patrz `.gitignore`).

```powershell
git clone https://github.com/JorisCos/LibriMix external/LibriMix
```

### Wariant standardowy (Linux/macOS, oficjalny skrypt bash)

```bash
cd external/LibriMix
bash generate_librimix.sh storage_dir
```

### Wariant Windows

`generate_librimix.sh` opiera się na narzędziach uniksowych, więc pod Windows
wygodniej skorzystać z `scripts/generate_librimix_windows.py`, który pobiera
LibriSpeech + WHAM i woła te same skrypty Pythonowe z `external/LibriMix/scripts`
bez pośrednictwa basha:

```powershell
python scripts/generate_librimix_windows.py `
  --storage_dir D:/Datasets `
  --librimix_repo external/LibriMix `
  --n_src 2
```

Efektem (niezależnie od wariantu) jest katalog w stylu:

```text
<LIBRI2MIX_ROOT>/wav8k/min/metadata/
  mixture_train-100_mix_both.csv
  mixture_dev_mix_both.csv
  mixture_test_mix_both.csv
```

### Manifesty projektu

Oficjalne metadane LibriMix mają nieco inny schemat kolumn niż oczekuje ten
projekt, więc `scripts/prepare_librimix.py` normalizuje je do wspólnego formatu
(`mix_path, s1_path, s2_path, noise_path`):

```powershell
python scripts/prepare_librimix.py `
  --librimix_root D:/Datasets/Libri2Mix `
  --sample_rate wav8k `
  --subset min `
  --mix_type mix_both `
  --train_split train-100 `
  --output_dir data/manifests
```

Powstają pliki `data/manifests/{train,val,test}.csv`, na które wskazują sekcje
`data.*_manifest` w konfigach. Manifesty zawierają bezwzględne ścieżki do
plików audio na dysku lokalnym, dlatego nie są wersjonowane — każdy, kto
klonuje repozytorium, generuje je u siebie.

### Dodatkowy szum (opcjonalnie)

`scripts/build_noises_index.py` indeksuje dowolny katalog z plikami `.wav`
(np. korpus MUSAN) do CSV, który dataset treningowy może domieszkowywać do
miksu niezależnie od szumu WHAM już obecnego w manifeście (patrz
`data.musan_noise_dir` / `data.musan_mix_probability` w configu).

```powershell
python scripts/build_noises_index.py --noise_dir D:/Datasets/musan/noise --output_csv data/noise_index.csv
```

## 4) Pliki konfiguracyjne

Każdy config w `configs/*.yaml` ma trzy sekcje:

- **`data`** — ścieżki do manifestów, częstotliwość próbkowania, długość
  segmentu treningowego oraz parametry losowej augmentacji (zakres SNR,
  gain mówców, docelowa głośność w dBFS, prawdopodobieństwo domieszkowania
  szumu MUSAN).
- **`model`** — `type` (`convtasnet` / `dprnn` / `sepformer`) plus parametry
  architektury przekazywane bezpośrednio do konstruktora modelu (patrz
  `src/bss/models/factory.py`).
- **`training`** — hiperparametry optymalizacji (LR, scheduler, early
  stopping), ustawienia AMP/VRAM oraz `exp_dir`, czyli katalog wyjściowy na
  checkpointy i metryki.

Gotowe presety: `configs/convtasnet_3.yaml`, `configs/dprnn.yaml`,
`configs/sepformer.yaml` (pełnowymiarowe treningi) oraz `configs/*_smoke.yaml`
(mikro-zbiory do szybkiej weryfikacji, że pipeline w ogóle się uruchamia).

## 5) Trening

```powershell
python scripts/train.py --config configs/convtasnet_3.yaml
```

Funkcja straty to permutation-invariant negative SI-SDR (`asteroid.losses.PITLossWrapper`
z własną implementacją kosztu w `src/bss/train/trainer.py`) — model nie jest karany
za zamianę kolejności mówców na wyjściu, bo strata liczona jest dla
najlepszego dopasowania estymat do referencji.

Co zapisuje się w `training.exp_dir`:

- `best.pt` / `last.pt` — checkpoint z najlepszą stratą walidacyjną oraz
  najświeższy stan (do wznowienia treningu),
- `metrics.json` — historia strat i LR per epoka,
- `sisnr_by_epoch.png` — wykres SI-SNR (train/val) w funkcji epoki.

**Wznowienie po przerwaniu:**

```powershell
python scripts/train.py --config configs/convtasnet_3.yaml --resume
```

**Bezpieczne zatrzymanie w trakcie treningu** (bez `Ctrl+C`, które i tak jest
obsłużone i również zapisuje checkpoint): utwórz plik `PAUSE` w katalogu
`exp_dir` — trener sprawdza jego obecność po każdym kroku i kończy epokę
zapisem stanu, zamiast przerywać w środku batcha.

`scripts/train_dprnn.py` i `scripts/train_sepformer.py` to cienkie wrappery
wokół tego samego `train_model()` z innym configiem domyślnym — wygodne, gdy
uruchamia się treningi wsadowo, ale funkcjonalnie równoważne wywołaniu
`scripts/train.py --config <odpowiedni_config>`.

## 6) Ewaluacja (SI-SNRi)

```powershell
python scripts/evaluate.py `
  --config configs/convtasnet_3.yaml `
  --checkpoint exp/convtasnet_3/best.pt `
  --output exp/convtasnet_3/eval_metrics.json
```

Metryką jakości jest **SI-SNRi** (SI-SNR improvement): różnica między SI-SNR
uzyskanym po separacji a SI-SNR liczonym tak, jakby modelem był "brak
separacji" (surowa mieszanina porównana z każdym mówcą osobno). Dodatnia
wartość oznacza realną poprawę względem trywialnego baseline'u. Ewaluacja
sama dobiera permutację wyjść do referencji (2 mówców → sprawdzane są obie
możliwe pary), więc wynik nie zależy od tego, na którym wyjściu sieć
"zdecydowała się" umieścić którego mówcę.

Wynik trafia do pliku JSON z polami `mean_sisnri_db`, `min_sisnri_db`,
`max_sisnri_db` oraz liczbą ewaluowanych próbek — to jest liczba, którą warto
raportować przy porównaniu architektur.

## 7) Inferencja na pojedynczym pliku

```powershell
python scripts/infer.py `
  --config configs/convtasnet_3.yaml `
  --checkpoint exp/convtasnet_3/best.pt `
  --input_wav D:/Samples/mix.wav `
  --output_dir exp/convtasnet_3/infer `
  --save_spectrograms `
  --save_waveforms
```

Skrypt wczytuje dowolny plik WAV (resampluje do częstotliwości z configu,
jeśli trzeba), zapisuje odseparowane ślady (`{prefix}_s1.wav`, `{prefix}_s2.wav`)
i opcjonalnie generuje wykresy porównawcze opisane w sekcji 8. Nie wymaga
plików referencyjnych — nadaje się więc do testowania na dowolnym nagraniu
spoza zbioru Libri2Mix.

## 8) Wizualizacja: spektrogramy i przebiegi czasowe

Moduł `src/bss/viz/spectrogram.py` generuje dwa rodzaje wykresów, spójne
strukturalnie: pierwszy wiersz to zawsze mieszanina, a każdy kolejny wiersz
odpowiada jednemu mówcy w układzie **źródło oryginalne | źródło odseparowane
| różnica**. Wszystkie osie Y (waveformy) mają wspólną, stałą skalę w obrębie
jednej figury, dzięki czemu amplitudy są bezpośrednio porównywalne, a
spektrogramy różnicowe używają osobnej, symetrycznej skali dB (-30…+30 dB),
żeby małe różnice nie ginęły na tle skali sygnału właściwego (-80…0 dB).

Modele trenowane z permutation-invariant SI-SDR mają arbitralną kolejność i
skalę wyjść — zanim cokolwiek zostanie narysowane, `_align_sources_to_reference()`
dobiera permutację minimalizującą scale-invariant MSE między estymatami a
referencjami (przez `scipy.optimize.linear_sum_assignment`) i przeskalowuje
każde odseparowane źródło do amplitudy referencji metodą najmniejszych
kwadratów. Bez tego kroku wykresy różnicowe pokazywałyby głównie przypadkową
zamianę kanałów albo różnicę wzmocnienia, a nie faktyczne błędy separacji.

**Pojedynczy plik** — flagi `--save_spectrograms` / `--save_waveforms` w
`scripts/infer.py` (patrz sekcja 7). Ponieważ `infer.py` działa na dowolnym
pliku bez referencji, porównanie ogranicza się do mieszaniny i estymat (bez
kolumny referencyjnej, bez korekty permutacji).

**Wiele próbek ze zbioru testowego** (z referencjami, więc z pełną korektą
permutacji/skali):

```powershell
python scripts/visualize_spectrogram.py `
  --config configs/convtasnet_3.yaml `
  --checkpoint exp/convtasnet_3/best.pt `
  --output_dir exp/convtasnet_3/visualizations `
  --num_samples 10 `
  --save_waveforms
```

Generuje `sample_000_spectrogram_comparison.png`, `sample_000_waveform_comparison.png`
itd. dla `--num_samples` kolejnych przykładów z `data.test_manifest`. Tytuł
każdego wykresu zawiera nazwę architektury (`model_label()`), co ułatwia
opisywanie ilustracji przy porównywaniu modeli.

## 9) Rozwiązywanie problemów

- **`ValueError: Unsupported model.type=...`** — sprawdź literówkę w
  `model.type`; dozwolone wartości i aliasy są wypisane w komunikacie błędu
  (patrz `resolve_model_type()` w `src/bss/models/factory.py`).
- **SepFormer + `AttributeError: module 'torchaudio' has no attribute
'list_audio_backends'`** — nowsze wersje `torchaudio` usunęły tę funkcję, a
  SpeechBrain wciąż jej oczekuje przy imporcie; `factory.py` wstrzykuje
  bezpieczny shim automatycznie, więc błąd nie powinien się pojawiać, ale
  jeśli występuje, sprawdź zainstalowaną wersję `torchaudio` względem
  `requirements.txt`.
- **Trening zapełnia VRAM / OOM** — zmniejsz `batch_size` lub podnieś
  `grad_accum_steps` (efektywny batch pozostaje taki sam), albo zmniejsz
  `cuda_cache_trim_threshold_pct`, żeby trener częściej zwalniał cache CUDA.
- **`external/LibriMix/scripts/create_librimix_from_metadata.py --types mix_clean`
  wywala się** — znany problem w oficjalnym skrypcie (próba zapisu do `noise/`
  bez wcześniejszego utworzenia katalogu); najprostszy obchodny sposób to
  generowanie od razu `--types mix_clean mix_both`.

## 10) Możliwe rozszerzenia

- Dodanie kolejnych architektur do `src/bss/models/factory.py` — wystarczy
  dopisać gałąź w `build_model()` i nowy config, reszta pipeline'u (dataset,
  trener, ewaluacja, wizualizacje) działa bez zmian.
- Wsparcie dla >2 mówców — obecnie `n_src=2` jest zaszyte w datasetach
  (`Libri2MixDynamicNoisyDataset`, `Libri2MixEvalDataset`) i w `evaluate.py`
  (`best_perm_sisnr` sprawdza tylko dwie permutacje); przy Libri3Mix trzeba by
  to uogólnić na `itertools.permutations`.
- Automatyczne generowanie tabeli porównawczej modeli (SI-SNRi + czas
  treningu + liczba parametrów) na podstawie plików `eval_metrics.json` z
  poszczególnych `exp/<model>/`.
