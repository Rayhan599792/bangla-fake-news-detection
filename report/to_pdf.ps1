# Converts a .docx to PDF with Microsoft Word (used to preview the report).
# Usage: powershell -File to_pdf.ps1 -In <docx> -Out <pdf>
#
# Word on this PC shows a start-up prompt ("Microsoft Word isn't your default program...") that blocks
# automation. While Word reports "busy", this script closes that one prompt (same as cancelling it).
# It does not change any Word or Windows setting.
param([string]$In, [string]$Out)

Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class Win { [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr h, uint m, IntPtr w, IntPtr l); }
"@

function Close-DefaultProgramPrompt {
  $pids = (Get-Process WINWORD -ErrorAction SilentlyContinue).Id
  $root = [System.Windows.Automation.AutomationElement]::RootElement
  $wins = $root.FindAll([System.Windows.Automation.TreeScope]::Children, [System.Windows.Automation.Condition]::TrueCondition)
  foreach ($e in $wins) {
    if (($pids -contains $e.Current.ProcessId) -and $e.Current.ClassName -eq '#32770') {
      $texts = $e.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition) |
        ForEach-Object { $_.Current.Name }
      if (($texts -join ' ') -like '*default program*') {
        [Win]::PostMessage([IntPtr]$e.Current.NativeWindowHandle, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero) | Out-Null
        "closed Word default-program prompt"
      }
    }
  }
}

function Invoke-Retry([scriptblock]$Block) {
  for ($i = 0; $i -lt 360; $i++) {
    try { return & $Block } catch {
      if ($_.Exception.HResult -eq -2147418111) { Close-DefaultProgramPrompt | Out-Host; Start-Sleep -Milliseconds 500 } else { throw }
    }
  }
  throw "Word stayed busy"
}

$w = New-Object -ComObject Word.Application
try {
  Invoke-Retry { $w.Visible = $false } | Out-Null
  Invoke-Retry { $w.DisplayAlerts = 0 } | Out-Null
  $d = Invoke-Retry { $w.Documents.Open($In, $false, $true, $false) }
  Invoke-Retry { $d.ExportAsFixedFormat($Out, 17) } | Out-Null
  Invoke-Retry { $d.Close([ref]0) } | Out-Null
} finally { Invoke-Retry { $w.Quit() } | Out-Null }
"saved $Out"
