"""Draw assets/memory.svg from measured numbers (experiments/SPIKE_RESULTS.md). No dependencies."""

ROWS = [  # label, copied GB, kvbranch GB, copied is an estimate
    ("8K context", 15.1, 6.4, False),
    ("32K context", 40.3, 10.3, True),
]
RAM = 24.0
W, H = 720, 298
X0, X1 = 130, 690  # plot area
MAX = 45.0
x = lambda gb: X0 + (X1 - X0) * gb / MAX

out = [f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img"
 aria-label="Peak memory for 8 branches of Qwen3-8B: at 8K context, 15.1 GB copied vs 6.4 GB with kvbranch; at 32K, about 40 GB copied (estimated, does not fit in 24 GB) vs 10.3 GB with kvbranch.">
<style>
  .bg{{fill:#ffffff}} .t1{{fill:#191919}} .t2{{fill:#666666}} .grid{{stroke:#e6e6e6}}
  .copy{{fill:#b3b3b3}} .kv{{fill:#257de0}} .ram{{stroke:#191919}} .est{{stroke:#b3b3b3}}
  @media (prefers-color-scheme: dark) {{
    .bg{{fill:#191919}} .t1{{fill:#efefef}} .t2{{fill:#9c9c9c}} .grid{{stroke:#333333}}
    .copy{{fill:#5c5c5c}} .kv{{fill:#338ced}} .ram{{stroke:#efefef}} .est{{stroke:#5c5c5c}}
  }}
  text{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}}
</style>
<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
  <line x1="0" y1="0" x2="0" y2="6" class="est" stroke-width="2"/></pattern></defs>
<rect class="bg" width="{W}" height="{H}" rx="8"/>
<text class="t1" x="20" y="32" font-size="17" font-weight="600">Peak memory, 8 branches of Qwen3-8B (4-bit) on a 24 GB MacBook</text>
<text class="t2" x="20" y="54" font-size="13">Shared context stored once (kvbranch) vs. one copy per branch. Includes 4.3 GB of weights.</text>''']

for gb in (0, 10, 20, 30, 40):
    out.append(f'<line class="grid" x1="{x(gb):.1f}" y1="78" x2="{x(gb):.1f}" y2="244" stroke-width="1"/>')
    out.append(f'<text class="t2" x="{x(gb):.1f}" y="262" font-size="12" text-anchor="middle">{gb} GB</text>')

y = 86
for label, copied, kv, est in ROWS:
    out.append(f'<text class="t1" x="20" y="{y + 30}" font-size="14" font-weight="600">{label}</text>')
    fill = 'url(#hatch)' if est else ''
    cls = 'copy' if not est else ''
    bar = lambda yy, gb, c, f: (f'<rect {"class=%s" % chr(34) + c + chr(34) if c else ""} {"fill=" + chr(34) + f + chr(34) if f else ""} '
                                f'x="{X0}" y="{yy}" width="{x(gb) - X0:.1f}" height="24" rx="4"/>')
    out.append(bar(y, copied, cls, fill))
    if est:
        out.append(f'<rect class="est" fill="none" stroke-width="1.5" x="{X0}" y="{y}" width="{x(copied) - X0:.1f}" height="24" rx="4"/>')
    if est:  # label above the bar, clear of the hatching and the RAM line
        out.append(f'<text class="t2" x="{X0}" y="{y - 7}" font-size="13">~{copied:.0f} GB copied (estimated: doesn\'t fit in RAM)</text>')
    else:
        out.append(f'<text class="t2" x="{x(copied) + 8:.1f}" y="{y + 17}" font-size="13">{copied:.1f} GB copied</text>')
    out.append(bar(y + 28, kv, 'kv', ''))
    out.append(f'<text class="t1" x="{x(kv) + 8:.1f}" y="{y + 45}" font-size="13" font-weight="600">{kv:.1f} GB with kvbranch</text>')
    y += 88

out.append(f'<line class="ram" x1="{x(RAM):.1f}" y1="74" x2="{x(RAM):.1f}" y2="248" stroke-width="2" stroke-dasharray="5 4"/>')
out.append(f'<text class="t1" x="{x(RAM) + 6:.1f}" y="74" font-size="12">24 GB: all the RAM this Mac has</text>')
out.append(f'<text class="t2" x="20" y="286" font-size="12">Measured on an M4 Pro, MLX 0.32. 32K copied is estimated from KV size (144 KiB/token); it cannot run here.</text>')
out.append("</svg>")
open("assets/memory.svg", "w").write("\n".join(out))
print("wrote assets/memory.svg")
