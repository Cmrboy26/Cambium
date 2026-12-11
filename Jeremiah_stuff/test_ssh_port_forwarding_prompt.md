# Prompt & Verification Guide: Test Port Forwarding in a New SSH Session

You can feed this prompt to your local coding agent, or follow the step-by-step instructions yourself in a new terminal.

---

## Agent Prompt (for your local machine)

```markdown
Help me test and verify that my SSH port forwarding to Rosie (`dh-mgmt2.hpc.msoe.edu`) is working properly for all configured ports (`8421`, `8767`, `8000`).

Please guide me through or verify:
1. That my local machine is connected to MSOE GlobalVPN.
2. Opening a new SSH session to Rosie using `ssh rosie`.
3. Verifying that local listening sockets exist on ports 8421, 8767, and 8000 while the SSH session is open.
4. Testing an end-to-end HTTP request through each forwarded port to ensure traffic flows from my local browser/curl to the services running on Rosie.
```

---

## Step-by-Step Test Walkthrough

### Pre-Flight Check (Local Machine)
Ensure **GlobalVPN** is connected on your local computer.

---

### Step 1: Open the SSH Session
In a local terminal (PowerShell, WezTerm, or Bash), start the connection:

```bash
ssh rosie
```

Keep this terminal window open. Because of `LocalForward` in `~/.ssh/config`, this active SSH session is the tunnel forwarding ports `8421`, `8767`, and `8000` to your computer.

---

### Step 2: Test Service A — Neovim Markdown Preview (Port 8421)

1. **Inside your Rosie SSH terminal**:
   Open a markdown file in Neovim:
   ```bash
   nvim ~/Cambium-Colten/Jeremiah_stuff/local_setup_prompt.md
   ```
2. Trigger preview:
   * Type `<leader>mp` (or `:MarkdownPreview` and press Enter).
   * You will see a notification: `Markdown Preview ready at: http://127.0.0.1:8421/`
3. **On your local computer (Browser or second terminal)**:
   * Open: **`http://localhost:8421`**
   * You should see the rendered markdown page!
   * In Neovim, type any change—watch the browser live-reload instantly.
4. When done testing:
   * In Neovim, type `<leader>ms` (or `:MarkdownPreviewStop`).

---

### Step 3: Test Service B — Simulator Training Dashboard (Port 8767)

1. **Inside your Rosie SSH terminal**:
   Start the standalone dashboard:
   ```bash
   cd ~/Cambium-Colten/gpu-sim-minecraft
   .venv-rosie/bin/python -B -m simulator.training.dashboard --port 8767
   ```
   You should see:
   `Training dashboard: http://127.0.0.1:8767`
2. **On your local computer (Browser or second terminal)**:
   * Open: **`http://localhost:8767`**
   * Or run in a local terminal:
     ```bash
     curl http://localhost:8767/api/runs
     ```
   * You should see the simulator dashboard interface or a JSON response listing runs.
3. When done testing:
   * Press `Ctrl+C` on Rosie to stop the dashboard server.

---

### Troubleshooting Checklist

* **Connection Refused (`ERR_CONNECTION_REFUSED`)**:
  * Did you connect with `ssh rosie`? (The tunnel only exists while that SSH session is actively connected).
  * Is the service actually running on Rosie? (The port won't respond locally until the server on Rosie is actively listening).
* **Cannot resolve host or connection timeout**:
  * Check that your MSOE GlobalVPN is active on your local machine.
* **Port conflict (`bind: Address already in use`)**:
  * If you see this when running `ssh rosie`, another local application is already using that port. Check with `netstat -ano | findstr 8421` (Windows) or `lsof -i :8421` (Mac/Linux).
