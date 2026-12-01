# Git & Project Setup Guide

My reference notes for setting up and pushing my recommender-system project to GitHub.

---

## 1. The big picture

Code moves through **three places** before it reaches GitHub:

```
Your folder  →  Staging area  →  Local history  →  GitHub
 (you edit)    (git add)       (git commit)       (git push)
```

Analogy: posting a parcel. **Choose items** (`add`) → **seal the box with a label** (`commit`) → **send it** (`push`).

---

## 2. First-time setup, line by line

```bash
git init
git add .
git commit -m "Initial project setup"
git branch -M main
git remote add origin https://github.com/Zohreh-ai-nik/<repo-name>.git
git push -u origin main
```

| # | Command | What it does | How often |
|---|---|---|---|
| 1 | `git init` | Turns the folder into a git repository (creates a hidden `.git` folder that stores all history). | Once per project |
| 2 | `git add .` | Puts files into the **staging area**: "these are the changes I want to save". `.` = everything in this folder. Or one file: `git add README.md`. | Every time |
| 3 | `git commit -m "message"` | Saves a **snapshot** (save point) of the staged files into local history, with a message. Only on my computer; GitHub doesn't know yet. | Every time |
| 4 | `git branch -M main` | Names the branch `main` (GitHub's default name; older git uses `master`). | Once |
| 5 | `git remote add origin <url>` | Tells git **where GitHub is**: "my online copy lives at this URL, called `origin`". | Once |
| 6 | `git push -u origin main` | **Uploads** my commits to GitHub. `-u` remembers the pairing, so next time just `git push`. | First push only; then `git push` |

---

## 3. Day-to-day workflow

After each piece of work:

```bash
git add .
git commit -m "Add PyTorch training loop for MLP exercise"
git push
```

Or ask Claude in VS Code: *"Commit my changes with a clear message and push."*

### Useful checks

| Command | Shows |
|---|---|
| `git status` | What has changed and what is staged |
| `git log --oneline` | Commit history |
| `git remote -v` | Which GitHub URL the repo points to |

---

## 4. Errors I hit and what they mean

| Error | Meaning | Fix |
|---|---|---|
| `error: src refspec main does not match any` | No commits yet, so nothing to push. | Add a file, `git add`, `git commit`, then push. |
| `nothing to commit (create/copy files and use "git add" to track)` | The folder is empty, or nothing changed. | Create a file first, e.g. `echo "# recsys-from-scratch" > README.md` |
| `error: remote origin already exists` | The remote is already set. **Harmless.** | Don't run `git remote add` again. Check with `git remote -v`. |
| `detected dubious ownership` | Folder is on an external drive / different owner. | Run the `git config --global --add safe.directory <path>` command git suggests. |
| Push asks for a password | GitHub doesn't accept account passwords. | Use a Personal Access Token (GitHub → Settings → Developer settings), or run `gh auth login` once. |
| `Please tell me who you are` | git doesn't know my name/email. | See section 5. |

---

## 5. One-time machine setup (Ubuntu)

```bash
# Python, venv, git
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git

# Tell git who I am (personal email)
git config --global user.name "Zohreh Nikkhah"
git config --global user.email "your-personal-email@example.com"

# VS Code
sudo snap install code --classic

# GitHub CLI (optional, makes login and repo creation easy)
sudo apt install -y gh
gh auth login      # GitHub.com → HTTPS → Login with a web browser
```

---

## 6. Creating the project

```bash
mkdir -p ~/projects/fashion-coldstart-recsys
cd ~/projects/fashion-coldstart-recsys
git init
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install pandas polars numpy scikit-learn matplotlib jupyter pytest
pip freeze > requirements.txt
echo ".venv/" > .gitignore
echo "data/" >> .gitignore
echo ".env" >> .gitignore
code .
```

- `.venv` = a separate Python just for this project. **Activate it every session:** `source .venv/bin/activate`
- In VS Code: `Ctrl+Shift+P` → "Python: Select Interpreter" → choose `.venv` (once).
- `.gitignore` keeps the environment, large data and secrets out of GitHub.
- Tip: keep projects in the home folder (`~/projects/`) rather than an external drive; it's faster and avoids permission issues.

### Creating the GitHub repo

**Option A: website.** github.com → **+ → New repository** → name it → Public → **don't** tick "Add a README" → copy the URL → run section 2.

**Option B: GitHub CLI (one command after the first commit):**
```bash
gh repo create fashion-coldstart-recsys --public --source=. --push
```

---

## 7. Repo naming & description

- **Main project repo:** `fashion-coldstart-recsys`
- **Practice repo (optional):** `recsys-from-scratch`, or keep practice in a `learning/` folder inside the main repo:

```
fashion-coldstart-recsys/
├── learning/        ← weeks 1–4 practice (PyTorch, MovieLens)
├── src/             ← real project code
├── notebooks/
├── notes/
└── tests/
```

**Description:**
> Multimodal Semantic IDs to fix cold-start collapse in generative fashion recommendation, using H&M data, FashionCLIP and TIGER-style retrieval.

**Work-in-progress version:**
> Work in progress: building a multimodal fashion recommender from scratch to tackle cold-start items (H&M dataset).

**Topics:** `recommender-systems` `pytorch` `machine-learning` `deep-learning` `cold-start` `generative-recommendation` `semantic-ids` `multimodal` `fashion` `clip` `mlops`

---

## 8. Claude Code in VS Code: quick reference

1. Install: `Ctrl+Shift+X` → search "Claude Code" → Install.
2. Open: click the **Spark icon ✦** (top-right of the editor, or left sidebar).
3. Sign in (Claude plan) or launch VS Code from a terminal where my **personal** `ANTHROPIC_API_KEY` is set: `code .`
4. Set the permission mode to **Manual** (bottom of the prompt box) so I review every change.
5. Run `/init` once to create `CLAUDE.md`, then add:

```markdown
## How to work with me
- I'm relearning PyTorch and learning recommender systems. Explain concepts before code.
- For core ML code (training loops, losses, evaluation metrics), guide me step by step
  and let me write it; review my code instead of writing it for me.
- You may write boilerplate (configs, data download scripts, Docker, CI) directly.
- Ask me to predict results before running experiments.
```

| Shortcut / command | Does |
|---|---|
| Select code + `Alt+K` | Insert an @-mention of the selected lines |
| `@filename` | Give Claude a file as context |
| `/plan <task>` | Claude plans before changing anything |
| `Ctrl+Esc` | Switch focus between code and Claude |

---

## 9. Good habits

- Commit **small and often**, with clear messages; the history shows iteration to recruiters.
- Run `git status` before committing; make sure `.venv/` and `data/` aren't included.
- **Never commit secrets** (API keys, Kaggle tokens). Keep them in `.env`, which is git-ignored.
- Use a **personal** account/API key for portfolio work, never a work one.