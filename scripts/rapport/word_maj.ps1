param([string]$Docx, [string]$Pdf)
# Finalise le rapport dans Word : formules, champs, sommaire, listes, export PDF.
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx, $false, $false)
    # 1. paragraphes "EQ::<formule UnicodeMath>" -> vraies equations Word
    $n = 0
    foreach ($p in @($doc.Paragraphs)) {
        $t = $p.Range.Text
        if ($t.StartsWith("EQ::")) {
            $r = $p.Range
            $r.MoveEnd(1, -1) | Out-Null
            $r.Text = $t.Substring(4).TrimEnd("`r")
            $m = $doc.OMaths.Add($r)
            $m.OMaths.Item(1).BuildUp()
            $n++
        }
    }
    Write-Output "equations=$n"
    # 2. deux passes : numeros SEQ, puis sommaire / listes avec les bons numeros de page
    for ($i = 0; $i -lt 2; $i++) {
        $doc.Fields.Update() | Out-Null
        foreach ($t in $doc.TablesOfContents) { $t.Update() | Out-Null }
        foreach ($t in $doc.TablesOfFigures) { $t.Update() | Out-Null }
    }
    $doc.Save()
    $doc.ExportAsFixedFormat($Pdf, 17)
    $pages = $doc.ComputeStatistics(2)
    Write-Output "pages=$pages"
    $doc.Close($false)
}
finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
