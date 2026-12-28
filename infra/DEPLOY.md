# Déploiement d'EcoSort sur Azure

Une VM Ubuntu 24.04 exécute k3s. Traefik reçoit le trafic HTTP et le répartit :

| URL | Destination |
|---|---|
| `http://<VM_IP>/` | UI Streamlit |
| `http://<VM_IP>/api/...` | API FastAPI, préfixe `/api` retiré (Swagger : `/api/docs`) |

PostgreSQL et MLflow restent internes au cluster.

Suivre les étapes dans l'ordre : la CD a besoin de la VM, du Secret Kubernetes et des
secrets GitHub. Sauf mention contraire, les commandes se lancent depuis la racine du dépôt.

## 1. Provisionner la VM

Prérequis : `az`, `terraform` 1.9 ou plus récent, et une clé SSH dédiée, sans passphrase
car GitHub Actions l'utilise aussi.

```bash
ssh-keygen -t ed25519 -N "" -C ecosort-deploy -f ~/.ssh/ecosort_azure

az login
export ARM_SUBSCRIPTION_ID="$(az account show --query id -o tsv)"

cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
terraform init
terraform plan -out=ecosort.tfplan
terraform apply ecosort.tfplan
rm ecosort.tfplan

export VM_IP="$(terraform output -raw vm_public_ip)"
terraform output
cd ../..
```

Si Azure refuse la région ou la taille de VM (fréquent avec Azure for Students), changer
`location` ou `vm_size` dans `terraform.tfvars`.

L'état Terraform (`terraform.tfstate`) est local et ignoré par Git : une seule personne
gère l'infrastructure, et ce fichier est nécessaire pour `terraform destroy`.

Attendre la fin de l'installation de k3s :

```bash
ssh -i ~/.ssh/ecosort_azure azureuser@$VM_IP 'cloud-init status --wait && kubectl get nodes'
```

En cas d'échec, consulter `/var/log/cloud-init-output.log` sur la VM.

## 2. Créer le Secret Kubernetes

À faire une seule fois. Les valeurs sont générées sur la VM et ne passent pas par Git.

```bash
ssh -i ~/.ssh/ecosort_azure azureuser@$VM_IP 'bash -s' <<'REMOTE'
kubectl create namespace ecosort --dry-run=client -o yaml | kubectl apply -f -
kubectl create secret generic ecosort-secrets -n ecosort \
  --from-literal=POSTGRES_USER=ecosort \
  --from-literal=POSTGRES_PASSWORD="$(openssl rand -hex 24)" \
  --from-literal=SEED_API_KEY_KEVIN="$(openssl rand -hex 24)" \
  --from-literal=SEED_API_KEY_ZUZANNA="$(openssl rand -hex 24)" \
  --from-literal=SEED_API_KEY_LOCUST_USER="$(openssl rand -hex 24)"
REMOTE
```

Relire une clé API :

```bash
ssh -i ~/.ssh/ecosort_azure azureuser@$VM_IP \
  "kubectl get secret ecosort-secrets -n ecosort -o json | jq -r '.data.SEED_API_KEY_KEVIN | @base64d'"
```

`POSTGRES_PASSWORD` n'est appliqué qu'à la création du volume : le modifier ensuite dans le
Secret ne change pas le mot de passe de la base et casse la connexion. Le format complet est
décrit dans `infra/k8s/secret.yaml.template`.

## 3. Configurer les secrets GitHub Actions

Dans Settings > Secrets and variables > Actions :

| Secret | Valeur |
|---|---|
| `AZURE_VM_HOST` | IP publique (`terraform output -raw vm_public_ip`) |
| `AZURE_VM_USER` | `azureuser` |
| `AZURE_VM_SSH_KEY` | Contenu complet de la clé privée `~/.ssh/ecosort_azure` |

Ou avec la CLI GitHub :

```bash
gh secret set AZURE_VM_HOST --body "$VM_IP"
gh secret set AZURE_VM_USER --body azureuser
gh secret set AZURE_VM_SSH_KEY < ~/.ssh/ecosort_azure
```

`GITHUB_TOKEN` est fourni par GitHub : rien à créer pour pousser sur GHCR.

## 4. Premier déploiement

1. Fusionner la branche dans `main`. La CD construit les 3 images, puis déploie.
2. Les packages GHCR sont privés à leur création : ce premier déploiement échoue donc
   normalement avec `ImagePullBackOff`.
3. Passer les 3 packages en Public (page du package > Package settings > Change visibility) :
   - `mlops_ecosort_zuz_kev-api`
   - `mlops_ecosort_zuz_kev-ui`
   - `mlops_ecosort_zuz_kev-mlflow`
4. Relancer le job CD (Re-run failed jobs).

Pour garder les packages privés, créer à la place un `imagePullSecret` sur la VM, avec un
token GitHub limité à `read:packages` :

```bash
kubectl create secret docker-registry ghcr-pull -n ecosort \
  --docker-server=ghcr.io --docker-username=<utilisateur> --docker-password=<token>
kubectl patch serviceaccount default -n ecosort \
  -p '{"imagePullSecrets":[{"name":"ghcr-pull"}]}'
```

### Déployer à la main

Possible dès que les images existent sur GHCR. Le namespace doit être appliqué en premier.

```bash
scp -i ~/.ssh/ecosort_azure -r infra/k8s azureuser@$VM_IP:ecosort-k8s
ssh -i ~/.ssh/ecosort_azure azureuser@$VM_IP \
  'kubectl apply -f ecosort-k8s/namespace.yaml && kubectl apply -f ecosort-k8s/'
```

Cette commande utilise le tag `latest`. La CD, elle, fixe le tag du commit.

## 5. Vérifier

Sur la VM :

```bash
kubectl get pods,svc,hpa,ingress -n ecosort
kubectl top pods -n ecosort
```

Depuis son poste :

```bash
curl http://$VM_IP/api/health
curl -H "X-API-Key: <cle>" -F "file=@image.jpg" http://$VM_IP/api/predict
```

La cible du HPA affiche `<unknown>` pendant la première minute, le temps que metrics-server
collecte des mesures.

Ouvrir MLflow sur http://localhost:5000 (utiliser `5001:localhost:5000` si AirPlay occupe
le port) :

```bash
ssh -i ~/.ssh/ecosort_azure -L 5000:localhost:5000 azureuser@$VM_IP \
  kubectl port-forward -n ecosort svc/ecosort-mlflow 5000:5000
```

### Diagnostic

| Symptôme | Cause probable |
|---|---|
| `ImagePullBackOff` | Package GHCR encore privé, ou image pas encore poussée |
| `CreateContainerConfigError` | Secret `ecosort-secrets` absent ou incomplet |
| Pod bloqué en `Init` | PostgreSQL pas prêt : `kubectl logs deploy/ecosort-postgres -n ecosort` |
| CD : VM injoignable | VM arrêtée par l'auto-shutdown, ou `ssh_allowed_cidr` trop restrictif |

Revenir à la version précédente : `kubectl rollout undo deployment/ecosort-api -n ecosort`.

## 6. Contrôler les coûts

Prix publics relevés le 28 décembre 2026 pour `francecentral`, en USD hors taxes et hors
trafic sortant :

| Ressource | Prix | VM allumée 24 h/24 | VM allumée 14 h/jour |
|---|---|---|---|
| VM `Standard_B2ms` | 0,0944 par heure | 69 | 40 |
| Disque Standard SSD 32 Go (E4) | 2,64 par mois | 3 | 3 |
| IP publique Standard | 0,005 par heure | 4 | 4 |
| **Total par mois** | | **environ 75** | **environ 47** |

Un crédit de 91 USD couvre donc environ 5 semaines en continu, ou 8 semaines à 14 h/jour.

**Auto-shutdown.** Actif par défaut à 22 h, heure de Paris (variables `auto_shutdown_*`). La
VM est désallouée et n'est plus facturée ; le disque et l'IP le restent. Rien ne la redémarre
automatiquement, et la CD échoue tant qu'elle est arrêtée.

```bash
az vm start -g ecosort-mlops-rg -n ecosort-vm
az vm deallocate -g ecosort-mlops-rg -n ecosort-vm
```

L'IP, les données et le Secret sont conservés, et k3s relance les pods au démarrage.
Un `sudo shutdown` depuis la VM ne suffit pas : elle resterait facturée.

**Tout supprimer.** Efface aussi la base, les artefacts MLflow et le Secret :

```bash
cd infra/terraform
terraform destroy
az group exists -n ecosort-mlops-rg   # doit afficher false
```

Changer `k3s_version`, `admin_username`, la clé SSH ou `cloud-init.yaml` recrée la VM, donc
efface ces mêmes données. Toujours lire `terraform plan` avant d'appliquer.

## 7. Limites connues

- **HTTP sans TLS.** Les clés API circulent en clair. Le port 443 répond avec le certificat
  autosigné de Traefik ; un vrai certificat demande un nom de domaine.
- **SSH ouvert à Internet**, car les runners GitHub n'ont pas d'IP fixe. L'accès se fait par
  clé uniquement.
- **Un seul noeud, sans sauvegarde.** La perte de la VM entraîne celle des données.
