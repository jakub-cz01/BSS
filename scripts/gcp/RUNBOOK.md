# Runbook: trening v2 na Google Cloud (A100 40 GB, Spot)

Komendy PowerShell uruchamiasz na swoim PC (w `D:\Repositories\BSS`), komendy bash na maszynie wirtualnej (VM).
Ustaw raz zmienne w PowerShell (nazwa bucketu musi być globalnie unikalna, małe litery):

```powershell
$PROJECT = "gen-lang-client-0311585584"
$BUCKET  = "bss-datasets-2026"
$ZONE    = "us-central1-a"          # A100 w Europie: europe-west4-a / europe-west4-b
$VM      = "bss-a100"
```

## 0. Jednorazowo w konsoli (console.cloud.google.com)

1. **Activate full account** (bez tego GPU są zablokowane; kredyt 300 $ zostaje).
2. **Billing → Budgets & alerts**: budżet 250 $ z alertami 50/90/100 %.
3. **IAM & Admin → Quotas** (region `europe-west4`): poproś o
    - `GPUs (all regions)` (`GPUS_ALL_REGIONS`) = 1
    - `Preemptible NVIDIA A100 GPUs` (`PREEMPTIBLE_NVIDIA_A100_GPUS`) = 1
      Uzasadnienie np. „Academic research: training speech separation models”.

## 1. Przygotowanie PC

```powershell
winget install Google.CloudSDK          # potem otwórz nowy terminal
gcloud auth login
gcloud config set project $PROJECT
gcloud services enable compute.googleapis.com storage.googleapis.com
# limity przyznane? (oba muszą mieć limit >= 1)
gcloud compute regions describe europe-west4 --format="json(quotas)" | Select-String -Context 0,2 "A100"
gcloud compute project-info describe --format="json(quotas)" | Select-String -Context 0,2 "GPUS_ALL_REGIONS"
```

## 2. Wysyłka kodu i danych (~14 GB)

`-WithExp` dołącza lokalny postęp (`exp/v2`, w tym `last.pt`), więc runy zatrzymane lokalnie
będą kontynuowane w chmurze od tego samego kroku. Lokalnie NIE uruchamiaj potem tych samych runów.

```powershell
.\scripts\gcp\upload.ps1 -Bucket $BUCKET -Region europe-west4 -WithExp
```

Po zmianach w kodzie wystarczy ponownie: `.\scripts\gcp\upload.ps1 -Bucket $BUCKET -SkipData`
(a na VM: `gcloud storage rsync gs://$BUCKET/bss/code ~/BSS --recursive`).

## 3. Utworzenie VM

```powershell
gcloud compute instances create $VM --zone=$ZONE `
  --machine-type=a2-highgpu-1g `
  --provisioning-model=SPOT --instance-termination-action=STOP `
  --maintenance-policy=TERMINATE `
  --boot-disk-size=150GB --boot-disk-type=pd-balanced `
  --image-project=deeplearning-platform-release `
  --image-family=common-cu129-ubuntu-2204-nvidia-580 `
  --metadata=install-nvidia-driver=True `
  --metadata-from-file=startup-script=scripts\gcp\startup.sh `
  --scopes=cloud-platform
```

- Błąd o nieistniejącej rodzinie obrazu → wybierz aktualną:
  `gcloud compute images list --project deeplearning-platform-release --filter="family~common-cu12.*ubuntu-2204" --format="value(family)" | Sort-Object -Unique`
- `ZONE_RESOURCE_POOL_EXHAUSTED` (brak wolnych A100 Spot) → spróbuj `$ZONE="europe-west4-b"`, ewentualnie później.

## 4. Konfiguracja VM (~15 min)

```powershell
gcloud compute ssh $VM --zone=$ZONE
```

Na VM (pierwsze logowanie może czekać na instalację sterownika – odpowiedz `y`, jeśli zapyta):

```bash
BUCKET=bss-twojanazwa-2026
gcloud storage cp gs://$BUCKET/bss/code/scripts/gcp/setup_vm.sh ~/ && bash ~/setup_vm.sh $BUCKET
```

Na końcu muszą się pojawić nazwa GPU (`NVIDIA A100-SXM4-40GB`) i `9 passed`.

## 5. Test A – wydajność (~25 min, ~0,5–1 $)

```bash
~/BSS/scripts/gcp/run.sh --profile
tmux attach -t bss-profile        # podgląd; wyjście bez zatrzymywania: Ctrl+B, potem D
```

Na końcu wypisze zysk przepustowości dla 2/3/4 runów naraz, bez i z MPS. Szacunek czasu i kosztu całości
(4 runy naraz z MPS; podstaw cenę godziny Spot z konsoli):

```bash
cd ~/BSS && .venv/bin/python - <<'EOF'
import json
c = json.load(open("exp/v2/concurrency_4_mps.json"))["concurrency"]
alone = sum(r["alone_step_s"] for r in c["rows"])          # 4 modele, 1 wariant, po kolei
hours = 2 * 150 * 3475 * alone / c["throughput_gain_vs_sequential"] / 3600 * 1.12  # +~12% walidacja/PESQ
for price in (1.2, 1.6, 2.2):
    print(f"gain {c['throughput_gain_vs_sequential']}x  ~{hours:.0f} h  ~{hours*price:.0f} $ @ {price} $/h")
EOF
```

Jeśli zysk dla 3 runów jest prawie taki sam jak dla 4, użyj `--parallel 3`. Jeśli bez MPS wychodzi lepiej,
dodawaj `BSS_MPS=0` przed `run.sh`.

## 6. Test B – próbny przebieg 4 runów naraz (~10 min)

```bash
~/BSS/scripts/gcp/run.sh --smoke --parallel 4 --set training.num_workers=2 training.metric_workers=3 --eval_workers 3
tmux attach -t bss
```

Sprawdź (w drugim oknie SSH albo po odłączeniu od tmux):

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 5     # Ctrl+C kończy
grep -h "epoch 2/2" ~/BSS/exp/v2/smoke/*/run.log                            # 8 linii, peak ~5700-6000 MB
cat ~/BSS/exp/v2/smoke/summary.json | head -40
```

Smoke nie wyłącza VM i nie jest zapamiętywany do auto-wznowienia.

## 7. Właściwy trening

```bash
~/BSS/scripts/gcp/run.sh --parallel 4 --set training.num_workers=2 training.metric_workers=3 --eval_workers 3
tmux attach -t bss                # Ctrl+B, D = odłącz (trening działa dalej); potem `exit` z SSH
```

- Argumenty są zapamiętane: po restarcie / wywłaszczeniu VM trening wznawia się sam w tym samym trybie.
- Co 15 min `exp/v2` jest kopiowane do `gs://$BUCKET/bss/exp_v2`.
- Po ukończeniu wszystkich 8 runów i ewaluacji VM sama się wyłącza (płacisz wtedy już tylko za dysk).

## 8. Monitorowanie z PC

```powershell
gcloud compute instances describe $VM --zone=$ZONE --format="value(status)"     # RUNNING / TERMINATED
gcloud compute ssh $VM --zone=$ZONE --command "tail -n 15 ~/BSS/exp/v2/run_all_gcp.log; grep -h '^\[' ~/BSS/exp/v2/*/run.log | tail -n 8; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv"
gcloud compute ssh $VM --zone=$ZONE -- -t tmux attach -t bss                     # pełny podgląd na żywo
```

**Wywłaszczenie Spot** (status `TERMINATED` przed końcem treningu): `gcloud compute instances start $VM --zone=$ZONE`
– trening ruszy sam od ostatniego kroku. Automatycznie (zostaw okno PowerShell otwarte na PC):

```powershell
while ($true) {
  $s = gcloud compute instances describe $VM --zone=$ZONE --format="value(status)"
  $done = gcloud storage cat "gs://$BUCKET/bss/exp_v2/summary.json" 2>$null | Select-String '"test"' | Measure-Object
  if ($s -eq "TERMINATED" -and $done.Count -lt 8) { Write-Host "$(Get-Date) restart"; gcloud compute instances start $VM --zone=$ZONE }
  Start-Sleep 600
}
```

**Pauza wszystkiego** (zachowuje dokładną pozycję): `gcloud compute ssh $VM --zone=$ZONE --command "touch ~/BSS/exp/v2/PAUSE_ALL"`,
potem można zatrzymać VM: `gcloud compute instances stop $VM --zone=$ZONE`. Wznowienie: start VM
(startup script ruszy sam) albo ręcznie `~/BSS/scripts/gcp/run.sh`.

## 9. Synchronizacja wyników na PC

```powershell
gcloud storage rsync gs://$BUCKET/bss/exp_v2 D:\Repositories\BSS\exp\v2 --recursive
```

Można wołać w dowolnym momencie (aktualne do ostatnich 15 min). Wymuszenie natychmiastowej kopii z VM:
`gcloud compute ssh $VM --zone=$ZONE --command "gcloud storage rsync ~/BSS/exp/v2 gs://$BUCKET/bss/exp_v2 --recursive --exclude='^smoke/'"`

## 10. Sprzątanie (po pobraniu wyników)

```powershell
gcloud storage rsync gs://$BUCKET/bss/exp_v2 D:\Repositories\BSS\exp\v2 --recursive
gcloud compute instances delete $VM --zone=$ZONE          # dysk 150 GB kosztuje ~15 $/mies.
gcloud storage rm --recursive gs://$BUCKET                 # opcjonalnie (~0,3 $/mies.)
Remove-Item D:\Datasets\bss_gcp_data.tar                   # lokalne archiwum 14 GB
```
