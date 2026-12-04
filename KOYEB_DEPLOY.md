# Déploiement Koyeb (0 $) + Persistance Supabase

Ce guide déploie `gold_ai_trader` en mode autonome 24/7 (`--headless`, sans `agy` et sans interface web trading) sur **Koyeb Eco Free** avec persistance d'état sur **Supabase Storage**.

## 1. Préparer le bucket Supabase (0 $)
1. Crée un projet gratuit sur [supabase.com](https://supabase.com) (ou utilise un projet actif ; note que l'ancien `wuchsjvyyebaezjiqqyj.supabase.co` répond désormais `NXDOMAIN`).
2. Récupère dans **Project Settings → API** :
   - `SUPABASE_URL` (ex. `https://<project-ref>.supabase.co`)
   - `SUPABASE_SERVICE_ROLE_KEY` (`secret` / `service_role` key)
3. Le bot crée automatiquement le bucket privé `gold-trader-state` et y sauvegarde `state_snapshot.json.gz` (~430 Ko : `paper_account`, `paper_positions`, `episodes`, `semantic_rules`, `period_state.json`, `catchup_cursor.json`, `alerts.jsonl`, `funnel.jsonl`).

## 2. Pousser le code sur un dépôt GitHub privé
L'image Docker exclut via `.dockerignore` les caches 3 ans (`296 Mo`) pour rester ultra-légère : au démarrage sur Koyeb, le conteneur restaure l'état depuis Supabase et synchronise automatiquement les bougies récentes (`sync_all`).

## 3. Créer le service sur Koyeb
1. Va sur [app.koyeb.com](https://app.koyeb.com) → **Create Web Service** → **GitHub** (dépôt `gold_ai_trader`).
2. **Builder** : `Dockerfile` (détecté automatiquement).
3. **Instance** : **Free (Eco Nano, 512 MB RAM)** · **Region** : **Frankfurt (`fra`)** (proche des flux Swissquote/Europe).
4. **Port & Healthcheck** : port `8000`, chemin HTTP `/health`.
5. **Variables d'environnement** :
   - `SUPABASE_URL` = `https://<project-ref>.supabase.co`
   - `SUPABASE_SERVICE_ROLE_KEY` = `<ta-clé-service-role>`
   - `SUPABASE_BUCKET` = `gold-trader-state`
   - `TRADER_SYMBOL` = `EURUSD`
   - `TRADER_TF` = `15m`
   - *(Optionnel pour alertes instantanées)* `TELEGRAM_BOT_TOKEN` et `TELEGRAM_CHAT_ID`
6. **Keepalive anti-veille** : sur [cron-job.org](https://cron-job.org), ajoute un ping HTTP GET toutes les **10–14 minutes** sur `https://<ton-app>.koyeb.app/health`.
