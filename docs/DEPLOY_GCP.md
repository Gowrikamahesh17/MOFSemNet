# Deploying MOFSemNet on Google Cloud (one VM, HTTPS, one password)

Goal: a link such as `https://34-123-45-67.sslip.io` that Prof. Jalali can open at any time (no laptop needed), protected by a
user name and password. The app is the Docker image from `Dockerfile.webapp`; `deploy/gcp/` adds HTTPS and the password.

**Plan in one line:** create a small VM, copy the project and the saved models onto it, run `docker compose`, send the link.

## 0. What it needs and what it costs

| | |
|---|---|
| VM | `e2-standard-2` (2 vCPU, **8 GB RAM**), Debian 12, 50 GB disk. 4 GB is too small for the models plus the language models. |
| Cost (rough, check the [price calculator](https://cloud.google.com/products/calculator)) | about **$50 a month** if it runs 24 hours a day (VM about $0.07 to $0.08 an hour, disk about $5, a static IP is free while the VM runs). |
| Your $50 credit | about one month 24/7, or **two to three months if you stop the VM when nobody needs it** (a stopped VM costs only the disk, about $5 a month). |
| Safety net | set a **budget alert** (step 1) so a forgotten VM cannot use up the credit unnoticed. |

University credits sometimes have an expiry date or exclude some services: check the credit page in the GCP console
(Billing, Credits) before you start.

## 1. One-time setup on your laptop

1. Install the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) and run `gcloud init` (log in, pick or create a project).
2. In the console: **Billing, Budgets & alerts, Create budget**: amount $40, alerts at 50%, 90%, 100%.
3. Enable the API (once): `gcloud services enable compute.googleapis.com`
4. Choose a zone close to the professor (for example `europe-west3-a` Frankfurt or `us-central1-a`); the commands below use a variable:

```bash
export ZONE=europe-west3-a
export REGION=${ZONE%-*}
```

## 2. Create the VM, a fixed IP and the firewall rule

```bash
gcloud compute addresses create mofsemnet-ip --region=$REGION
gcloud compute firewall-rules create allow-web --allow=tcp:80,tcp:443 --target-tags=web
gcloud compute instances create mofsemnet \
  --zone=$ZONE --machine-type=e2-standard-2 \
  --image-family=debian-12 --image-project=debian-cloud \
  --boot-disk-size=50GB --boot-disk-type=pd-balanced \
  --address=mofsemnet-ip --tags=web
gcloud compute addresses describe mofsemnet-ip --region=$REGION --format='value(address)'    # note this IP, e.g. 34.123.45.67
```

Your link name uses that IP with dashes and the free `sslip.io` service, which gives a real HTTPS certificate without buying a
domain. For `34.123.45.67` it is `34-123-45-67.sslip.io`. (If you own a domain, point an A record at the IP and use that instead.)

## 3. Install Docker on the VM

```bash
gcloud compute ssh mofsemnet --zone=$ZONE
# now on the VM:
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
exit            # log out and back in so the docker group applies
```

## 4. Copy the project and the models to the VM

Run this on your laptop, in the repo folder. It sends the code **including work you have not committed**, the data file, the
embeddings and the saved models (about 800 MB, so the upload takes a few minutes), and leaves out `node_modules`, `.venv`, PDFs and
build output.

```bash
cd ~/github/MOFSemNet
tar czf /tmp/mofsemnet_deploy.tgz \
  --exclude='frontend/node_modules' --exclude='frontend/dist' --exclude='__pycache__' --exclude='*.pdf' \
  Dockerfile.webapp requirements.txt backend content papers src frontend deploy \
  data/raw data/embeddings outputs/models/mofsemnet_models
gcloud compute scp /tmp/mofsemnet_deploy.tgz mofsemnet:~ --zone=$ZONE
gcloud compute ssh mofsemnet --zone=$ZONE --command='mkdir -p ~/MOFSemNet && tar xzf ~/mofsemnet_deploy.tgz -C ~/MOFSemNet && ls ~/MOFSemNet'
```

## 5. Choose the password and start the app

On the VM:

```bash
cd ~/MOFSemNet
export DOMAIN=34-123-45-67.sslip.io                      # your IP, with dashes
export PROF_HASH="$(docker run --rm caddy:2 caddy hash-password --plaintext 'choose-a-long-password')"
docker compose -f deploy/gcp/docker-compose.gcp.yml up -d --build
docker compose -f deploy/gcp/docker-compose.gcp.yml logs -f webapp        # Ctrl+C to leave the log
```

The first build takes about 10 to 15 minutes (PyTorch and the other libraries). The models load in the background when the app
starts; the first Live Demo prediction downloads ChemBERTa / MolT5 once (a few minutes), after which they are kept in a Docker volume.

Open `https://<DOMAIN>` in a browser, log in with user **`professor`** and your password, and try one prediction yourself first.

Do not put `PROF_HASH` in a `.env` file without doubling every `$` to `$$`; exporting it in the shell as above avoids the problem.

## 6. Share it

Send the professor the link, the user name (`professor`) and the password (in a separate message). Tell them the first
prediction after a restart can take a minute while the models load.

## 7. Day-to-day

| Task | Command (laptop) |
|---|---|
| Stop the VM to save credit (the link stops working; nothing is lost) | `gcloud compute instances stop mofsemnet --zone=$ZONE` |
| Start it again (the same IP and link come back; the app restarts by itself) | `gcloud compute instances start mofsemnet --zone=$ZONE` |
| See what you have spent | Console, Billing, Reports |
| Update the app after code changes | repeat step 4, then on the VM `docker compose -f deploy/gcp/docker-compose.gcp.yml up -d --build` |
| Look at errors | on the VM `docker compose -f deploy/gcp/docker-compose.gcp.yml logs --tail=100 webapp` |
| Delete everything when the thesis is submitted | `gcloud compute instances delete mofsemnet --zone=$ZONE` then `gcloud compute addresses delete mofsemnet-ip --region=$REGION` |

The IP address is only free while it is attached to a running VM; a reserved address on a **stopped** VM costs a little each hour
(cents a day). If you stop the VM for weeks, release the address and create a new one later (the link will change).

## 8. If something goes wrong

- **The page does not open:** check `gcloud compute firewall-rules list` shows `allow-web`, and that the VM has the `web` tag.
  Certificate problems usually mean the `DOMAIN` has a typo or ports 80 and 443 are blocked; look at `docker compose ... logs caddy`.
- **Live Demo says "saved models not found":** step 4 did not copy `outputs/models/mofsemnet_models`; on the VM check that
  `~/MOFSemNet/outputs/models/mofsemnet_models/manifest.json` exists.
- **Predictions are very slow or the app restarts:** the VM is probably out of memory; check with `docker stats`. Use `e2-standard-4`
  (16 GB) if needed (stop the VM, change the machine type in the console, start it).
- **Forgot the password:** repeat the `PROF_HASH` line in step 5 with a new one and run `docker compose ... up -d` again.

## 9. Security notes

- The password is the only protection; use a long one and do not reuse it. Anyone who has the link and password can use the demo.
- The thesis text, models and data are on the VM's disk. Delete the VM after submission.
- Only ports 80 and 443 are open; the app itself (port 8000) is reachable only through Caddy.
