# GitHub & DigitalOcean Deployment Guide

## Prerequisites

1. **Install Git** from https://git-scm.com/download/win
2. **Create a GitHub account** at https://github.com
3. **Have a DigitalOcean account** (create at https://www.digitalocean.com)

## Step 1: Setup Git Locally

Open PowerShell and configure git:

```powershell
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

## Step 2: Initialize Repository

Navigate to your project folder and initialize git:

```powershell
cd e:\Mbithi\analysis2
git init
git add .
git commit -m "Initial commit: Viral Load prediction Flask app"
```

## Step 3: Create GitHub Repository

1. Go to https://github.com/new
2. Create a new repository named `mbithi-analysis2`
3. **Do NOT initialize with README, .gitignore, or license** (we already have these)
4. Copy the repository URL (https://github.com/YOUR_USERNAME/mbithi-analysis2.git)

## Step 4: Push to GitHub

In PowerShell:

```powershell
cd e:\Mbithi\analysis2

# Add the remote
git remote add origin https://github.com/YOUR_USERNAME/mbithi-analysis2.git

# Push to GitHub
git branch -M main
git push -u origin main
```

## Step 5: Deploy to DigitalOcean

### Option A: Using DigitalOcean App Platform (Recommended - Easiest)

1. Go to https://cloud.digitalocean.com
2. Click **Create** → **App Platform**
3. Connect your GitHub account
4. Select repository: `mbithi-analysis2`
5. Branch: `main`
6. **Edit App Spec** and ensure it matches our `app.yaml`:
   - HTTP Port: 8080
   - Run Command: `gunicorn --bind 0.0.0.0:8080 wsgi:app`
7. Click **Create Resources** (this will deploy automatically)
8. Wait ~5 minutes for deployment
9. DigitalOcean gives you a live URL

### Option B: Using DigitalOcean Droplet (More Control)

1. Create a Droplet (Ubuntu 22.04, Basic, $5/month minimum)
2. SSH into droplet
3. Clone your repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/mbithi-analysis2.git
   cd mbithi-analysis2
   ```
4. Install dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
5. Run with Gunicorn:
   ```bash
   gunicorn --bind 0.0.0.0:8080 wsgi:app
   ```
6. Set up Nginx as reverse proxy (optional but recommended)
7. Use systemd to keep app running

### Option C: Using Docker (Most Professional)

1. In DigitalOcean, go to **Container Registry**
2. Create a new registry
3. On your local machine:
   ```powershell
   docker build -t your-username/mbithi-vl-app .
   docker push your-username/mbithi-vl-app
   ```
4. Create a Droplet with Docker pre-installed
5. Pull and run:
   ```bash
   docker pull your-username/mbithi-vl-app
   docker run -p 8080:8080 your-username/mbithi-vl-app
   ```

## Important Notes

- **Update app.yaml**: Replace `YOUR_GITHUB_USERNAME` with your actual GitHub username
- **Model file**: Make sure `model.pkl` is in your repository (it is)
- **Data file**: `Clean_Data.csv` should be available (update .gitignore if you want to exclude it)
- **Environment variables**: Store secrets in DigitalOcean's environment variables, not in code
- **Scaling**: DigitalOcean App Platform handles automatic scaling

## Environment Variables (for DigitalOcean)

Add these in App Platform settings:
- FLASK_ENV=production
- PYTHONUNBUFFERED=1

## Monitoring

- DigitalOcean App Platform shows logs in the dashboard
- Check health: Visit your app URL
- Use DigitalOcean CLI for advanced monitoring

## Updates

After making changes:
```powershell
git add .
git commit -m "Describe your changes"
git push origin main
# DigitalOcean will auto-redeploy
```

---

For more help, visit:
- https://docs.digitalocean.com/products/app-platform/
- https://docs.digitalocean.com/products/droplets/
