"""src/cli.py — CLI Thumalien v2 avec Typer + Rich."""
import json
import logging
from pathlib import Path
from typing import Optional
import typer
from rich import print as rprint
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

app = typer.Typer(name="thumalien", help="🛡️  Thumalien v2 — Fake News Detection", rich_markup_mode="rich")
console = Console()

def setup_logging(level: str = "INFO"):
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

@app.command()
def run(
    query: str = typer.Argument(..., help="Terme de recherche"),
    lang: Optional[str] = typer.Option("fr", "--lang", "-l"),
    limit: int = typer.Option(50, "--limit", "-n", min=1, max=500),
    keywords: Optional[str] = typer.Option(None, "--keywords", "-k", help="Mots-clés séparés par des virgules"),
    save_json: Optional[Path] = typer.Option(None, "--save", "-s"),
    log_level: str = typer.Option("INFO", "--log-level"),
):
    """🚀 Lance le pipeline complet."""
    setup_logging(log_level)
    from src.pipeline import ThumalienPipeline
    kw_list = [k.strip() for k in keywords.split(",")] if keywords else []
    pipeline = ThumalienPipeline()
    results = pipeline.run(query=query, lang=lang, limit=limit, keywords=kw_list)
    _print_run_summary(results)
    if save_json:
        out = {k: v for k, v in results.items() if k != "posts"}
        out["posts_count"] = len(results.get("posts", []))
        with open(save_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        rprint(f"[green]✅ Sauvegardé → {save_json}[/green]")

@app.command()
def analyze(
    text: str = typer.Argument(..., help="Texte à analyser"),
    log_level: str = typer.Option("WARNING", "--log-level"),
):
    """🔍 Analyse un texte unique."""
    setup_logging(log_level)
    from src.pipeline import ThumalienPipeline
    pipeline = ThumalienPipeline()
    result = pipeline.analyze_single(text)
    cred = result.get("credibility", {})
    emo  = result.get("emotion", {})
    expl = result.get("explanation", {})
    label = cred.get("label", "douteux")
    score = cred.get("credibility_score", 0.5)
    icons = {"fake":"🔴","douteux":"🟡","fiable":"🟢"}
    colors = {"fake":"red","douteux":"yellow","fiable":"green"}
    console.print(Panel(
        f"{icons.get(label,'⚪')} [bold]{label.upper()}[/bold] — Score : [cyan]{score:.1%}[/cyan]\n"
        f"Émotion : [yellow]{emo.get('dominant_emotion','?')}[/yellow] | VADER : {emo.get('vader_compound',0):+.3f}\n\n"
        f"[dim]{expl.get('summary','')}[/dim]",
        title=f"{text[:60]}...", border_style=colors.get(label,"cyan"),
    ))

@app.command()
def train(
    data: Optional[Path] = typer.Option(None, "--data", "-d"),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
    model: Optional[str] = typer.Option(None, "--model", "-m"),
    epochs: int = typer.Option(4, "--epochs", "-e"),
    batch_size: int = typer.Option(8, "--batch", "-b"),
    example: bool = typer.Option(False, "--example"),
    log_level: str = typer.Option("INFO", "--log-level"),
):
    """🤖 Fine-tune le classifieur."""
    setup_logging(log_level)
    from src.training.train import train as run_train
    metrics = run_train(data_path=data, output_dir=output, base_model=model,
                        epochs=epochs, batch_size=batch_size, use_example_data=example or data is None)
    t = Table(title="Training Results", header_style="bold green")
    t.add_column("Metric"); t.add_column("Value", justify="right")
    for k in ["eval_accuracy","eval_f1_macro","eval_precision","eval_recall"]:
        t.add_row(k.replace("eval_","").replace("_"," ").title(), f"{metrics.get(k,0):.1%}")
    console.print(t)

@app.command()
def db_init(log_level: str = typer.Option("INFO","--log-level")):
    """🗄️  Initialise la base de données."""
    setup_logging(log_level)
    from src.database.connection import init_db, test_connection
    if test_connection():
        init_db()
        rprint("[green]✅ Base de données initialisée.[/green]")
    else:
        rprint("[red]❌ Connexion PostgreSQL impossible.[/red]")
        raise typer.Exit(1)

@app.command()
def dashboard(port: int = typer.Option(8501, "--port", "-p")):
    """📊 Lance le dashboard Streamlit."""
    import subprocess, sys
    rprint(f"[cyan]🚀 Dashboard sur http://localhost:{port}[/cyan]")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "src/dashboard/app.py",
                    f"--server.port={port}", "--server.headless=true"], check=True)

def _print_run_summary(results: dict):
    t = Table(title="Pipeline Results", header_style="bold cyan")
    t.add_column("Metric", style="bold white"); t.add_column("Value", justify="right")
    t.add_row("Posts analysés",     str(results.get("total_analyzed",0)))
    t.add_row("🔴 Fake",            str(results.get("fake_count",0)))
    t.add_row("🟡 Douteux",         str(results.get("douteux_count",0)))
    t.add_row("🟢 Fiable",          str(results.get("fiable_count",0)))
    t.add_row("Score moyen",        f"{results.get('avg_credibility_score',0):.1%}")
    t.add_row("Durée",              f"{results.get('duration_seconds',0):.1f}s")
    t.add_row("⚡ CO₂",             f"{results.get('emissions_kg_co2',0):.6f} kg")
    console.print(t)

if __name__ == "__main__":
    app()
