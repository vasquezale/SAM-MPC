# [ESTILOS: modules/capture/styles.py]
# Version_1.0 (Exact Logic from Fabian)

PALETTE = {
    "bg_main":     "#0a0a0a",
    "bg_secondary":"#111111",
    "bg_tertiary": "#1a1a1a",
    "panel":       "#141414",
    "border":      "#2a2a2a",
    "accent_amber":"#e8c84a",   # Cine amber
    "accent_red":  "#c0392b",   # Blood red
    "accent_blue": "#4a9ade",   # Cold blue
    "text_main":   "#d4cfc8",
    "text_dim":    "#5a5550",
    "text_bright": "#f0ebe3",
    "green_ok":    "#2ecc71",
    "hover":       "#1f1f1f",
}

STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {PALETTE['bg_main']};
    color: {PALETTE['text_main']};
    font-family: 'Courier New', 'Consolas', monospace;
    font-size: 12px;
}}

QGroupBox {{
    border: 1px solid {PALETTE['border']};
    border-top: 2px solid {PALETTE['accent_amber']};
    margin-top: 8px;
    padding-top: 10px;
    color: {PALETTE['accent_amber']};
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top center;
    padding: 0 5px;
}}

QPushButton {{
    background-color: {PALETTE['bg_tertiary']};
    border: 1px solid {PALETTE['border']};
    padding: 8px 15px;
    color: {PALETTE['text_main']};
    text-transform: uppercase;
    font-weight: bold;
    letter-spacing: 1px;
}}
QPushButton:hover {{
    background-color: {PALETTE['hover']};
    border-color: {PALETTE['accent_amber']};
}}
QPushButton#primary {{
    border: 1px solid {PALETTE['accent_amber']};
    color: {PALETTE['accent_amber']};
}}
QPushButton#primary:hover {{
    background-color: {PALETTE['accent_amber']};
    color: {PALETTE['bg_main']};
}}
QPushButton:disabled {{
    color: {PALETTE['text_dim']};
    border-color: {PALETTE['bg_tertiary']};
}}

QLabel {{
    color: {PALETTE['text_main']};
    background: transparent;
}}
QLabel#title {{
    color: {PALETTE['accent_amber']};
    font-size: 22px;
    letter-spacing: 6px;
    font-weight: bold;
}}
QLabel#subtitle {{
    color: {PALETTE['text_dim']};
    font-size: 9px;
    letter-spacing: 3px;
}}
QLabel#status_ok {{ color: {PALETTE['green_ok']}; }}
QLabel#status_warn {{ color: {PALETTE['accent_amber']}; }}
QLabel#status_err {{ color: {PALETTE['accent_red']}; }}

QComboBox {{
    background-color: {PALETTE['bg_tertiary']};
    color: {PALETTE['text_main']};
    border: 1px solid {PALETTE['border']};
    padding: 5px 8px;
}}
QComboBox:hover {{ border-color: {PALETTE['accent_amber']}; }}

QSlider::groove:horizontal {{
    height: 3px;
    background: {PALETTE['border']};
}}
QSlider::handle:horizontal {{
    background: {PALETTE['accent_amber']};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}

QCheckBox {{ color: {PALETTE['text_main']}; spacing: 8px; }}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {PALETTE['border']};
    background: {PALETTE['bg_tertiary']};
}}
QCheckBox::indicator:checked {{
    background: {PALETTE['accent_amber']};
    border-color: {PALETTE['accent_amber']};
}}

QProgressBar {{
    background: {PALETTE['bg_tertiary']};
    border: 1px solid {PALETTE['border']};
    height: 4px;
    text-align: center;
}}
QProgressBar::chunk {{ background: {PALETTE['accent_amber']}; }}

QStatusBar {{
    background: {PALETTE['bg_secondary']};
    border-top: 1px solid {PALETTE['border']};
    color: {PALETTE['text_dim']};
    font-size: 10px;
}}

QFrame#separator {{ background: {PALETTE['border']}; max-height: 1px; }}
"""
