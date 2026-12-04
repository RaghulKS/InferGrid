param(
    [Parameter(Mandatory=$true)][string]$ConfigPath,
    [switch]$SelfTest,
    [switch]$QueueSelfTest
)
$ErrorActionPreference = 'Stop'
$config = Get-Content -LiteralPath $ConfigPath -Raw | ConvertFrom-Json
if ($config.thread -notmatch '^[a-f0-9-]{36}$' -or
    $config.endpoint -notmatch '^[a-zA-Z0-9_.-]+@[a-zA-Z0-9.-]+$' -or
    $config.socket -notmatch '^/[a-zA-Z0-9/_.-]+$' -or
    $config.workspace -notmatch '^/[a-zA-Z0-9/_.-]+$' -or
    $config.interval_seconds -lt 30) { throw 'Invalid private watcher configuration' }

function Send-Event([string]$message) {
    $output = & $config.codex queue --thread $config.thread --message $message --resume 2>&1
    if ($LASTEXITCODE -ne 0) { throw "Chat notification failed: $output" }
    Add-Content -LiteralPath $config.log -Value "$(Get-Date -Format o) $message $output"
}

function New-Events($jobs, $known) {
    $events = @()
    foreach ($job in $jobs) {
        if ($job.id -notmatch '^\d+$' -or $job.state -notmatch '^[A-Z_]+$') {
            throw 'Invalid scheduler response'
        }
        if ($known[$job.id] -ne $job.state) {
            $events += "InferGrid shell monitor: owned SLURM job $($job.id) is $($job.state). Inspect and continue the active project; collect outputs for terminal jobs."
            $known[$job.id] = $job.state
        }
    }
    return $events
}

if ($SelfTest) {
    $known = @{}
    $first = @(New-Events @(@{id='123';state='PENDING'}) $known)
    $repeat = @(New-Events @(@{id='123';state='PENDING'}) $known)
    $change = @(New-Events @(@{id='123';state='COMPLETED'}) $known)
    if ($first.Count -ne 1 -or $repeat.Count -ne 0 -or $change.Count -ne 1) {
        throw 'State-change deduplication failed'
    }
    if ($QueueSelfTest) {
        Send-Event 'InferGrid shell monitor self-test: event delivery works. Continue the active project; no allocation state changed.'
    }
    Write-Output 'Watcher self-check passed; unchanged polls emit no messages.'
    exit 0
}

# The exclusive handle prevents duplicate watchers for this private state file.
$lock = [System.IO.File]::Open($config.state + '.lock', 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $known = @{}
    if (Test-Path -LiteralPath $config.state) {
        $known = Get-Content -LiteralPath $config.state -Raw | ConvertFrom-Json -AsHashtable
    }
    $failures = 0
    while (-not (Test-Path -LiteralPath $config.stop_file)) {
        try {
            $command = "python3 $($config.workspace)/project/scripts/amarel/watch_status.py --manifest $($config.workspace)/slurm-ownership.json"
            $result = & wsl.exe -d Ubuntu -- ssh -S $config.socket -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 $config.endpoint $command 2>&1
            if ($LASTEXITCODE -ne 0) { throw "SSH/accounting check failed: $result" }
            $snapshot = ($result -join "`n") | ConvertFrom-Json
            $next = @{} + $known
            foreach ($message in @(New-Events $snapshot.jobs $next)) { Send-Event $message }
            if ($failures -ge 3) { Send-Event 'InferGrid shell monitor: SSH/accounting checks recovered. Continue the active project.' }
            $known = $next
            $known | ConvertTo-Json | Set-Content -LiteralPath ($config.state + '.tmp')
            Move-Item -LiteralPath ($config.state + '.tmp') -Destination $config.state -Force
            $failures = 0
        } catch {
            $failures += 1
            Add-Content -LiteralPath $config.log -Value "$(Get-Date -Format o) $_"
            if ($failures -eq 3) {
                Send-Event 'InferGrid shell monitor: three SSH/accounting checks failed. Inspect the dedicated connection; authentication may be required. No jobs were changed.'
            }
        }
        Start-Sleep -Seconds $config.interval_seconds
    }
} finally { $lock.Dispose() }
