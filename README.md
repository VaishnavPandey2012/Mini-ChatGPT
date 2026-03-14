# 🤖 Mini-ChatGPT

A self-hosted, Wikipedia-trained AI assistant with a modern dark UI — deployable to the cloud in minutes via GitHub + Render.

---

## ✨ Features

| | |
|---|---|
| **Wikipedia Downloader** | Fetches and cleans articles by topic |
| **LSTM Language Model** | 2-layer word-level LSTM, trains on your corpus |
| **Auto-save / Auto-load** | Best checkpoint saved each epoch; loads on startup |
| **Safe Live Learning** | Users 👍 responses → safety-filtered → micro fine-tune |
| **Modern Dark UI** | ChatGPT-style interface, typewriter effect, responsive |
| **Zero hardcoded secrets** | All credentials come from environment variables |
| **One-click cloud deploy** | GitHub → Render free tier, no local server needed |

---

## 🔒 Security

- No passwords in source code — credentials come from environment variables only
- `.env` is in `.gitignore` and is never committed
- On Render, set secrets in the dashboard Environment tab
- Sessions use HttpOnly and SameSite=Lax cookies (Secure flag on HTTPS)
- Security headers on every response

---

## 🚀 Deploy to the Cloud (Render — Free)

1. Push this repo to your GitHub account
2. Go to render.com → New → Web Service
3. Connect your GitHub repo (Render detects render.yaml automatically)
4. Under Environment, add:

   | Key | Value |
   |---|---|
   | `SECRET_KEY` | any long random string |
   | `ADMIN_USERNAME` | your admin username |
   | `ADMIN_PASSWORD` | strong password |
   | `USER_USERNAME` | regular user username |
   | `USER_PASSWORD` | strong password |

5. Click Create Web Service — done

---

## 💻 Run Locally

```bash
pip install flask torch wikipedia numpy tqdm python-dotenv gunicorn

cp .env.example .env
# edit .env and fill in your credentials

python app.py
# open http://localhost:5000
```

---

## 📖 Workflow

Login as admin → Download Wikipedia Data → Train Model → Chat

Users can give thumbs up on responses to feed safe examples into live learning.

---

## 🧠 Live Learning Safety

When a user gives a thumbs-up, the exchange goes through the safety filter first. It blocks weapons instructions, self-harm content, hate speech, personal data, adult content, and spam. Only clean factual examples enter the buffer. Once 50 accumulate, a micro fine-tune runs with a very small learning rate (0.0001) so the model cannot be destabilised by a few bad inputs.

---

## 🗂 Structure

```
mini-chatgpt/
├── app.py               Flask app
├── config.py            Settings from env vars
├── model_utils.py       Vocabulary, LSTM, generation
├── train_model.py       Training pipeline
├── wiki_downloader.py   Wikipedia downloader
├── safety_filter.py     Content safety layer
├── online_learner.py    Live learning background thread
├── .env.example         Copy to .env locally
├── render.yaml          Render deployment config
├── Procfile             gunicorn start command
├── requirements.txt
├── .gitignore
├── users.json           Local fallback credentials
├── model/               Trained model files (gitignored)
├── dataset/             corpus.txt (gitignored)
├── templates/
│   ├── login.html
│   ├── chat.html
│   └── admin.html
└── static/
    ├── css/style.css
    └── js/chat.js, admin.js
```

---

## 📄 License

MIT
