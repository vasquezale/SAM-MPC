# [MODULO: modules/capture/styles.py | v2.0]
"""Film Noir palette and Qt stylesheet for capture GUI.

Only data — no classes, no logic.
"""

PALETTE = {
    "bg_main":       "#0a0a0a",
    "bg_secondary":  "#111111",
    "bg_tertiary":   "#1a1a1a",
    "panel":         "#141414",
    "border":        "#2a2a2a",
    "accent_amber":  "#e8c84a",
    "accent_red":    "#c0392b",
    "accent_blue":   "#4a9ade",
    "text_main":     "#d4cfc8",
    "text_dim":      "#5a5550",
    "text_bright":   "#f0ebe3",
    "green_ok":      "#2ecc71",
    "hover":         "#1f1f1f",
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
    left: 10px;
    padding: 0 4px;
    color: {PALETTE['accent_amber']};
}}
QPushButton {{
    background-color: {PALETTE['bg_tertiary']};
    color: {PALETTE['text_main']};
    border: 1px solid {PALETTE['border']};
    padding: 8px 16px;
    font-family: 'Courier New', monospace;
    font-size: 11px;
    letter-spacing: 1px;
}}
QPushButton:hover {{
    background-color: {PALETTE['hover']};
    border-color: {PALETTE['accent_amber']};
    color: {PALETTE['accent_amber']};
}}
QPushButton:pressed {{
    background-color: {PALETTE['accent_amber']};
    color: {PALETTE['bg_main']};
}}
QPushButton:disabled {{
    color: {PALETTE['text_dim']};
    border-color: {PALETTE['bg_tertiary']};
}}
QPushButton#primary {{
    background-color: {PALETTE['accent_amber']};
    color: {PALETTE['bg_main']};
    border: none;
    font-weight: bold;
    letter-spacing: 2px;
}}
QPushButton#primary:hover {{
    background-color: #f0d060;
    color: {PALETTE['bg_main']};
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
QLabel#status_ok {{
    color: {PALETTE['green_ok']};
}}
QLabel#status_warn {{
    color: {PALETTE['accent_amber']};
}}
QLabel#status_err {{
    color: {PALETTE['accent_red']};
}}
QProgressBar {{
    background: {PALETTE['bg_tertiary']};
    border: 1px solid {PALETTE['border']};
    height: 4px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{
    background: {PALETTE['accent_amber']};
}}
QScrollBar:vertical {{
    background: {PALETTE['bg_secondary']};
    width: 8px;
    border: none;
}}
QScrollBar::handle:vertical {{
    background: {PALETTE['border']};
    min-height: 20px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical:hover {{
    background: {PALETTE['accent_amber']};
}}
QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {{ height: 0; }}
QStatusBar {{
    background: {PALETTE['bg_secondary']};
    border-top: 1px solid {PALETTE['border']};
    color: {PALETTE['text_dim']};
    font-size: 10px;
}}
QFrame#separator {{
    background: {PALETTE['border']};
    max-height: 1px;
}}
"""
