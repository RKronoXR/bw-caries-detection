from pathlib import Path
import pandas as pd

csv_path = Path("reports/leaderboard.csv")
html_path = Path("reports/leaderboard.html")

df = pd.read_csv(csv_path)

html = df.to_html(index=False, float_format="{:.4f}".format)

html_path.write_text(f"""
<html>
<head>
<title>CariesWing-Detect Leaderboard</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 40px; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ccc; padding: 8px; text-align: center; }}
th {{ background-color: #f2f2f2; }}
</style>
</head>
<body>
<h1>CariesWing-Detect Experiment Leaderboard</h1>
{html}
</body>
</html>
""")

print("Saved:", html_path)
