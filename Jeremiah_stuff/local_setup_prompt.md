# Local Machine SSH & Port Forwarding Setup

Use this prompt on your local computer (with Pi or any coding agent), or run the terminal commands below directly.

---

## Agent Prompt (for your local machine)

```markdown
Configure my local SSH configuration to connect to the Rosie HPC cluster (`dh-mgmt2.hpc.msoe.edu`) and set up port forwarding for local services running on Rosie.

Please inspect or create my `~/.ssh/config` file (on Windows: `$HOME\.ssh\config`) and add or update the `Host rosie` entry with the following settings:

```ssh
Host rosie
    HostName dh-mgmt2.hpc.msoe.edu
    User cojonkeddiej@ad.msoe.edu
    ServerAliveInterval 30
    ServerAliveCountMax 3

    # Local port forwards (Rosie -> Localhost)
    LocalForward 8421 127.0.0.1:8421     # Neovim Markdown Preview
    LocalForward 8767 127.0.0.1:8767     # Standalone Minecraft Sim Dashboard
    LocalForward 8000 127.0.0.1:8000     # FastAPI Backend & Web UI
```

Requirements:
1. If `~/.ssh/config` does not exist, create the `~/.ssh` directory and file with proper permissions (`600` on Unix/Git Bash).
2. If `Host rosie` already exists, update or append the `LocalForward` lines without duplicating existing entries.
3. Verify the file syntax when done.
```

---

## Direct Terminal Setup Commands

### Windows (PowerShell)
```powershell
$sshDir = "$HOME\.ssh"; if (!(Test-Path $sshDir)) { New-Item -ItemType Directory -Path $sshDir -Force }
@"

Host rosie
    HostName dh-mgmt2.hpc.msoe.edu
    User cojonkeddiej@ad.msoe.edu
    ServerAliveInterval 30
    ServerAliveCountMax 3
    LocalForward 8421 127.0.0.1:8421
    LocalForward 8767 127.0.0.1:8767
    LocalForward 8000 127.0.0.1:8000
"@ | Out-File -Append -Encoding utf8 "$sshDir\config"
```

### Linux / macOS / Git Bash
```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
cat << 'EOF' >> ~/.ssh/config

Host rosie
    HostName dh-mgmt2.hpc.msoe.edu
    User cojonkeddiej@ad.msoe.edu
    ServerAliveInterval 30
    ServerAliveCountMax 3
    LocalForward 8421 127.0.0.1:8421
    LocalForward 8767 127.0.0.1:8767
    LocalForward 8000 127.0.0.1:8000
EOF
chmod 600 ~/.ssh/config
```

---

## Port Reference
| Port | Service | Access URL |
|---|---|---|
| **8421** | Neovim Markdown Preview (`<leader>mp`) | `http://localhost:8421` |
| **8767** | GPU Sim Training Dashboard | `http://localhost:8767` |
| **8000** | Cambium FastAPI Web UI | `http://localhost:8000` |
