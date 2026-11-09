function Add-Posting {
    param([string]$Company = "TODO", [string]$Link = "TODO")
    $text = Get-Clipboard -Raw
    if ($text.Length -lt 1200) { Write-Host "Clipboard has only $($text.Length) characters. Not saved."; return }
    if ($text -match 'Get-Clipboard|Set-Content') { Write-Host "Clipboard holds a command. Not saved."; return }
    $nums = Get-ChildItem data\eval\postings_txt\P*.txt | ForEach-Object { [int]($_.BaseName -replace '\D','') }
    $n = 1 + $(if ($nums) { ($nums | Measure-Object -Maximum).Maximum } else { 0 })
    $id = "P{0:D2}" -f $n
    Set-Content "data\eval\postings_txt\$id.txt" $text -Encoding utf8
    Add-Content data\eval\postings_sources.txt "$id | $Company | $(Get-Date -Format 'd MMM yyyy') | $Link"
    Write-Host "$id saved, $($text.Length) characters"
}
