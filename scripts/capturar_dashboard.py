"""
Captura screenshots REAIS das abas do dashboard Streamlit usando Chromium
headless (Playwright), salvando-os em docs/assets/ para o README.

Pré-requisitos:
  pip install streamlit playwright && python -m playwright install chromium
  python scripts/semear_dados_demo.py   # dados para as abas exibirem conteúdo

Execução (raiz): python scripts/capturar_dashboard.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.utils import ensure_dir

ASSETS = ensure_dir(RAIZ / "docs" / "assets")
PORTA = 8517
URL = f"http://localhost:{PORTA}"

# (rótulo da aba no app.py, nome do arquivo gerado)
ABAS = [
    ("Painel de Alertas", "dashboard_painel"),
    ("Detalhe da Inspeção", "dashboard_detalhe"),
    ("Ordens de Serviço", "dashboard_ordens"),
    ("Nova Inspeção", "dashboard_nova_inspecao"),
    ("Base Vetorial", "dashboard_base_vetorial"),
]


def aguardar_streamlit(proc: subprocess.Popen, tentativas: int = 90) -> None:
    """Sonda o endpoint de saúde até o servidor responder 'ok'."""
    url_saude = f"{URL}/_stcore/health"
    for _ in range(tentativas):
        if proc.poll() is not None:
            raise RuntimeError("Streamlit encerrou inesperadamente.")
        try:
            with urllib.request.urlopen(url_saude, timeout=2) as resposta:
                if resposta.read().strip() == b"ok":
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError("Streamlit não respondeu ao health-check a tempo.")


def main() -> None:
    ambiente = {
        **os.environ,
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
        "STREAMLIT_SERVER_HEADLESS": "true",
    }
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run",
            str(RAIZ / "dashboard" / "app.py"),
            "--server.headless=true",
            f"--server.port={PORTA}",
        ],
        cwd=str(RAIZ),
        env=ambiente,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        aguardar_streamlit(proc)

        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            navegador = p.chromium.launch()
            pagina = navegador.new_page(viewport={"width": 1500, "height": 950})
            pagina.goto(URL, wait_until="networkidle")
            pagina.wait_for_timeout(5000)

            for rotulo, arquivo in ABAS:
                pagina.get_by_role("tab", name=rotulo).click()
                pagina.wait_for_timeout(3000)
                destino = ASSETS / f"{arquivo}.png"
                pagina.screenshot(path=str(destino), full_page=True)
                print(f"[capture] {rotulo} -> {destino.name}")

            navegador.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()

    print("Screenshots salvos em:", ASSETS)


if __name__ == "__main__":
    main()
