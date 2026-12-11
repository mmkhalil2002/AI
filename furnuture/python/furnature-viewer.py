"""Database driven furniture viewer. All geometry is supplied by URDF packages."""
from __future__ import annotations
import os, sys, sqlite3, math, configparser, time, tempfile, xml.etree.ElementTree as ET
from copy import deepcopy
from urllib.parse import quote_plus
from pathlib import Path
from dataclasses import dataclass
from PySide6.QtCore import Qt, QTimer, QEvent, QSize, QPoint, QRect, QUrl
from PySide6.QtGui import QAction, QImage, QPixmap, QPainter, QPageSize, QPen, QIcon, QColor, QDesktopServices, QTransform
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QSlider, QVBoxLayout, QHBoxLayout, QGridLayout,
    QSplitter, QScrollArea, QFileDialog, QMessageBox, QMenu, QComboBox, QToolBar,
    QGroupBox, QFormLayout, QCheckBox, QFrame, QToolButton, QDialog, QStackedWidget, QColorDialog,
    QTabWidget)
from PySide6.QtPrintSupport import QPrinter, QPrintDialog, QPrintPreviewDialog
import pybullet as pb
import numpy as np

TR = {
 'en': {'library':'Furniture library','add':'Add databases','scan':'Scan folder','dimensions':'Dimensions and notes','movement':'Movement controls','language':'Language','print':'Print and Export','english':'English','arabic':'العربية','front':'Front','back':'Back','left':'Left side','right':'Right side','top':'Top','bottom':'Bottom','3d':'3D','current':'Current view','all':'All views','preview':'Print Preview','print_action':'Print','pdf':'Export PDF','png':'Export PNG','closed':'Closed/home state','warning':'Visualization only. Dimensions and structural safety are not certified.','missing':'No bilingual dimension metadata is available.','status':'Status','open':'Open','close':'Close','fit':'Fit','reset':'Reset model','empty':'Select a furniture model','unit':'cm','cancel':'Cancel'},
 'ar': {'library':'مكتبة الأثاث','add':'إضافة قواعد بيانات','scan':'فحص مجلد','dimensions':'الأبعاد والملاحظات','movement':'عناصر الحركة','language':'اللغة / Language','print':'الطباعة والتصدير','english':'English','arabic':'العربية','front':'أمامي','back':'خلفي','left':'الجانب الأيسر','right':'الجانب الأيمن','top':'علوي','bottom':'سفلي','3d':'ثلاثي الأبعاد','current':'العرض الحالي','all':'جميع المساقط','preview':'معاينة الطباعة','print_action':'طباعة','pdf':'تصدير PDF','png':'تصدير PNG','closed':'الحالة المغلقة','warning':'للتصور فقط. الأبعاد والسلامة الإنشائية غير معتمدة.','missing':'بيانات الأبعاد الثنائية غير متاحة.','status':'الحالة','open':'فتح','close':'إغلاق','fit':'ملاءمة','reset':'إعادة ضبط النموذج','empty':'اختر قطعة أثاث','unit':'سم','cancel':'إلغاء'}
}

MATERIAL_TEXT = {
    'en': {
        'button':'Material', 'title':'Material recommendations',
        'intro':'Suggested material palette for the frame, drawers and moving components. Confirm dimensions, load ratings and local requirements before building.',
        'search':'Find on Amazon', 'frame_search':'Search frame tube on Amazon', 'supplier_search':'Open 96 in matching stock listing', 'connector_search':'Search frame connector on Amazon', 'selected_label':'Selected candidate', 'note':'The selected frame candidate is linked to a supplier listing with matching alloy, section and stock length. Amazon results checked were too short. Confirm current stock, shipping, alloy certification and the complete bed design with a qualified engineer before building.',
        'frame':'Main frame', 'frame_spec':'Primary frame members: industrial structural 6061-T6 aluminum square tube. The model frame is 210 cm long, so each long side rail needs stock at least 210 cm (83 in) before cutting. The engineer must specify the cross-section, wall thickness and load rating. The blue connector is a separate part and must also be sized and approved. Do not use thin-wall hobby/craft tubing.',
        'frame_pick':'6061-T6 aluminum square tube, 2 x 2 in with 1/4 in wall, 96 in stock. The supplier lists 35 ksi yield strength; the stock exceeds the 83 in rail length. Candidate only: an engineer must approve the section, connections and load capacity.', 'frame_mismatch':'Amazon match: none verified. The 2 x 2 in, 1/4 in wall Amazon results checked are 48 in and 72 in long (the shared screenshot also showed a 24 in piece), so they are too short. The selected 96 in candidate is from Smith Metal Shop, not Amazon; confirm availability and shipping with the seller.', 'connector_pick':'Separate matching structural aluminum corner/gusset connector (blue L-shape shown in Build)',
        'front':'Drawer fronts', 'front_spec':'18 mm oak-veneered cabinet plywood with sealed edges and a clear water-based finish.',
        'front_pick':'18 mm oak-veneered cabinet plywood panel',
        'box':'Drawer boxes', 'box_spec':'12 mm birch plywood sides with 6 mm plywood bottoms; select runners to fit the actual drawer depth and load.',
        'box_pick':'12 mm birch plywood + 6 mm plywood drawer-bottom sheet',
        'ladder':'Ladder and supports', 'ladder_spec':'Simple straight aluminum ladder with slim aluminum-colored rails, dark anti-slip treads and two compact dark curved hooks—one above each side rail—matching the shared ladder reference. The hook, upper rail and any safety retainer must be engineered and approved together.',
        'ladder_pick':'Aluminum ladder with anti-slip rungs, rubber feet and paired top hooks',
        'deck':'Bed deck / slats', 'deck_spec':'Ventilated aluminum slats or an engineered aluminum deck system, sized and spaced by the approved structural drawing.',
        'deck_pick':'Ventilated aluminum bed-support slats, rated for the approved span and load',
        'hardware':'Fasteners and finish', 'hardware_spec':'Stainless bolts, washers, nylon-lock nuts and external corner/gusset brackets matched to the factory hole pattern; use an anodized or durable powder-coat finish.',
        'hardware_pick':'Stainless bolts + washers + nylon-lock nuts for the angle’s existing holes'
    },
    'ar': {
        'button':'\u0627\u0644\u0645\u0648\u0627\u062f', 'title':'\u0627\u0642\u062a\u0631\u0627\u062d\u0627\u062a \u0627\u0644\u0645\u0648\u0627\u062f',
        'intro':'\u0645\u0648\u0627\u062f \u0645\u0642\u062a\u0631\u062d\u0629 \u0644\u0644\u0647\u064a\u0643\u0644 \u0648\u0627\u0644\u0623\u062f\u0631\u0627\u062c \u0648\u0627\u0644\u0623\u062c\u0632\u0627\u0621 \u0627\u0644\u0645\u062a\u062d\u0631\u0643\u0629. \u062a\u062d\u0642\u0642 \u0645\u0646 \u0627\u0644\u0623\u0628\u0639\u0627\u062f \u0648\u062a\u062d\u0645\u0644 \u0627\u0644\u0623\u062d\u0645\u0627\u0644 \u0648\u0627\u0644\u0645\u062a\u0637\u0644\u0628\u0627\u062a \u0627\u0644\u0645\u062d\u0644\u064a\u0629 \u0642\u0628\u0644 \u0627\u0644\u062a\u0646\u0641\u064a\u0630.',
        'search':'\u0627\u0628\u062d\u062b \u0641\u064a Amazon', 'frame_search':'\u0627\u0628\u062d\u062b \u0639\u0646 \u0623\u0646\u0628\u0648\u0628 \u0627\u0644\u0647\u064a\u0643\u0644 \u0641\u064a Amazon', 'supplier_search':'\u0627\u0641\u062a\u062d \u0642\u0637\u0639\u0629 \u0645\u0644\u0627\u0626\u0645\u0629 \u0628\u0637\u0648\u0644 96 \u0628\u0648\u0635\u0629', 'connector_search':'\u0627\u0628\u062d\u062b \u0639\u0646 \u0648\u0635\u0644\u0629 \u0627\u0644\u0647\u064a\u0643\u0644 \u0641\u064a Amazon', 'selected_label':'\u0627\u0644\u062e\u064a\u0627\u0631 \u0627\u0644\u0645\u062d\u062f\u062f', 'note':'\u0627\u0644\u062e\u064a\u0627\u0631 \u0627\u0644\u0645\u062d\u062f\u062f \u0644\u0644\u0647\u064a\u0643\u0644 \u0645\u0631\u062a\u0628\u0637 \u0628\u0625\u0639\u0644\u0627\u0646 \u0645\u0648\u0631\u0651\u062f \u064a\u0637\u0627\u0628\u0642 \u0627\u0644\u0633\u0628\u064a\u0643\u0629 \u0648\u0627\u0644\u0645\u0642\u0637\u0639 \u0648\u0627\u0644\u0637\u0648\u0644. \u0642\u0637\u0639 Amazon \u0627\u0644\u062a\u064a \u062a\u0645 \u0641\u062d\u0635\u0647\u0627 \u0643\u0627\u0646\u062a \u0623\u0642\u0635\u0631. \u062a\u062d\u0642\u0642 \u0645\u0646 \u0627\u0644\u0645\u062e\u0632\u0648\u0646 \u0648\u0627\u0644\u0634\u062d\u0646 \u0648\u0634\u0647\u0627\u062f\u0629 \u0627\u0644\u0633\u0628\u064a\u0643\u0629 \u0648\u0627\u0644\u062a\u0635\u0645\u064a\u0645 \u0643\u0627\u0645\u0644\u0627\u064b \u0645\u0639 \u0645\u0647\u0646\u062f\u0633 \u0645\u0624\u0647\u0644 \u0642\u0628\u0644 \u0627\u0644\u062a\u0646\u0641\u064a\u0630.',
        'frame':'\u0627\u0644\u0647\u064a\u0643\u0644 \u0627\u0644\u0631\u0626\u064a\u0633\u064a', 'frame_spec':'\u0627\u0644\u0639\u0646\u0627\u0635\u0631 \u0627\u0644\u0623\u0633\u0627\u0633\u064a\u0629: \u0623\u0646\u0628\u0648\u0628 \u0645\u0631\u0628\u0639 \u0645\u0646 \u0633\u0628\u064a\u0643\u0629 \u0623\u0644\u0645\u0646\u064a\u0648\u0645 6061-T6 \u0635\u0646\u0627\u0639\u064a \u0647\u064a\u0643\u0644\u064a. \u0637\u0648\u0644 \u0627\u0644\u0647\u064a\u0643\u0644 \u0641\u064a \u0627\u0644\u0646\u0645\u0648\u0630\u062c 210 \u0633\u0645\u060c \u0644\u0630\u0644\u0643 \u064a\u062c\u0628 \u0623\u0646 \u064a\u0643\u0648\u0646 \u0637\u0648\u0644 \u0643\u0644 \u0642\u0637\u0639\u0629 \u0627\u0644\u062e\u0634\u0648\u062f \u0627\u0644\u0637\u0648\u064a\u0644\u0629 210 \u0633\u0645 (83 \u0628\u0648\u0635\u0629) \u0639\u0644\u0649 \u0627\u0644\u0623\u0642\u0644 \u0642\u0628\u0644 \u0627\u0644\u0642\u0635. \u064a\u062d\u062f\u062f \u0627\u0644\u0645\u0647\u0646\u062f\u0633 \u0627\u0644\u0645\u0642\u0637\u0639 \u0648\u0633\u0645\u0643 \u0627\u0644\u062c\u062f\u0627\u0631 \u0648\u062a\u062d\u0645\u0644 \u0627\u0644\u0623\u062d\u0645\u0627\u0644. \u0627\u0644\u0648\u0635\u0644\u0629 \u0627\u0644\u0632\u0631\u0642\u0627\u0621 \u0645\u0646\u0641\u0635\u0644\u0629 \u0648\u064a\u062c\u0628 \u0627\u0639\u062a\u0645\u0627\u062f\u0647\u0627.',
        'frame_pick':'\u0623\u0646\u0628\u0648\u0628 \u0645\u0631\u0628\u0639 \u0623\u0644\u0645\u0646\u064a\u0648\u0645 6061-T6\u060c \u0645\u0642\u0637\u0639 2 x 2 \u0628\u0648\u0635\u0629 \u0648\u0633\u0645\u0643 1/4 \u0628\u0648\u0635\u0629\u060c \u0645\u062e\u0632\u0648\u0646 96 \u0628\u0648\u0635\u0629. \u064a\u0630\u0643\u0631 \u0627\u0644\u0645\u0648\u0631\u0651\u062f \u0645\u0642\u0627\u0648\u0645\u0629 \u062e\u0636\u0648\u0639 35 \u0623\u0644\u0641 psi\u061b \u0648\u0647\u0648 \u0623\u0637\u0648\u0644 \u0645\u0646 \u062e\u0634\u062f 83 \u0628\u0648\u0635\u0629. \u0647\u0630\u0627 \u062e\u064a\u0627\u0631 \u0645\u0628\u062f\u0626\u064a \u0641\u0642\u0637\u061b \u064a\u062c\u0628 \u0623\u0646 \u064a\u0639\u062a\u0645\u062f \u0645\u0647\u0646\u062f\u0633 \u0627\u0644\u0645\u0642\u0637\u0639 \u0648\u0627\u0644\u0648\u0635\u0644\u0627\u062a \u0648\u062a\u062d\u0645\u0644 \u0627\u0644\u0623\u062d\u0645\u0627\u0644.', 'frame_mismatch':'\u0644\u0645 \u064a\u062a\u0645 \u062a\u0623\u0643\u064a\u062f \u0645\u0646\u062a\u062c \u0645\u0637\u0627\u0628\u0642 \u0641\u064a Amazon. \u0627\u0644\u0642\u0637\u0639 2 x 2 \u0628\u0648\u0635\u0629 \u0648\u0633\u0645\u0643 1/4 \u0628\u0648\u0635\u0629 \u0627\u0644\u062a\u064a \u062a\u0645 \u0641\u062d\u0635\u0647\u0627 \u0637\u0648\u0644\u0647\u0627 48 \u064872 \u0628\u0648\u0635\u0629 (\u0648\u0638\u0647\u0631\u062a 24 \u0628\u0648\u0635\u0629 \u0641\u064a \u0627\u0644\u0635\u0648\u0631\u0629). \u0647\u064a \u0623\u0642\u0635\u0631 \u0645\u0646 \u0627\u0644\u0644\u0627\u0632\u0645. \u0627\u0644\u062e\u064a\u0627\u0631 96 \u0628\u0648\u0635\u0629 \u0645\u0646 Smith Metal Shop\u060c \u0648\u0644\u064a\u0633 Amazon\u061b \u062a\u062d\u0642\u0642 \u0645\u0646 \u0627\u0644\u0645\u062e\u0632\u0648\u0646 \u0648\u0627\u0644\u0634\u062d\u0646 \u0645\u0639 \u0627\u0644\u0645\u0648\u0631\u0651\u062f.', 'connector_pick':'\u0648\u0635\u0644\u0629 \u0632\u0627\u0648\u064a\u0629/\u062f\u0639\u0627\u0645\u0629 \u0647\u064a\u0643\u0644\u064a\u0629 \u0645\u0637\u0627\u0628\u0642\u0629 \u0644\u0644\u0634\u0643\u0644 L \u0627\u0644\u0623\u0632\u0631\u0642 \u0641\u064a \u0634\u0627\u0634\u0629 \u0627\u0644\u0628\u0646\u0627\u0621',
        'front':'\u0648\u0627\u062c\u0647\u0627\u062a \u0627\u0644\u0623\u062f\u0631\u0627\u062c', 'front_spec':'\u062e\u0634\u0628 \u0631\u0642\u0627\u0626\u0642 \u062e\u0632\u0627\u0626\u0646 \u0628\u0642\u0634\u0631 \u0633\u0646\u062f\u064a\u0627\u0646 \u0633\u0645\u0643 18 \u0645\u0645\u060c \u0645\u0639 \u062d\u0648\u0627\u0641 \u0645\u062d\u0643\u0645\u0629 \u0648\u0637\u0644\u0627\u0621 \u0645\u0627\u0626\u064a \u0634\u0641\u0627\u0641.',
        'front_pick':'\u0644\u0648\u062d \u062e\u0634\u0628 \u062e\u0632\u0627\u0626\u0646 \u0628\u0642\u0634\u0631 \u0633\u0646\u062f\u064a\u0627\u0646 \u0633\u0645\u0643 18 \u0645\u0645',
        'box':'\u0635\u0646\u0627\u062f\u064a\u0642 \u0627\u0644\u0623\u062f\u0631\u0627\u062c', 'box_spec':'\u062c\u0648\u0627\u0646\u0628 \u062e\u0634\u0628 \u0628\u0631\u0642\u064a\u0642 \u0633\u0645\u0643 12 \u0645\u0645 \u0648\u0642\u0627\u0639 6 \u0645\u0645. \u0627\u062e\u062a\u0631 \u0645\u0646\u0632\u0644\u0642\u0627\u062a \u062a\u0646\u0627\u0633\u0628 \u0627\u0644\u0639\u0645\u0642 \u0648\u0627\u0644\u062d\u0645\u0644 \u0627\u0644\u0641\u0639\u0644\u064a.',
        'box_pick':'\u062e\u0634\u0628 \u0628\u0631\u0642\u064a\u0642 \u0628\u0631\u0642\u064a 12 \u0645\u0645 + \u0644\u0648\u062d \u0642\u0627\u0639\u062f\u0629 \u062f\u0631\u062c 6 \u0645\u0645',
        'ladder':'\u0627\u0644\u0633\u0644\u0645 \u0648\u0627\u0644\u062f\u0639\u0627\u0645\u0627\u062a', 'ladder_spec':'\u0623\u0646\u0628\u0648\u0628 \u0623\u0644\u0645\u0646\u064a\u0648\u0645 \u0623\u0648 \u0642\u0637\u0639 \u0623\u0644\u0645\u0646\u064a\u0648\u0645 \u0645\u0634\u0643\u0644\u0629 \u0645\u0639 \u062f\u0631\u062c\u0627\u062a \u0645\u0627\u0646\u0639\u0629 \u0644\u0644\u0627\u0646\u0632\u0644\u0627\u0642 \u0648\u0645\u062b\u0628\u062a\u0627\u062a \u062d\u062c\u0632 \u0645\u0646 \u0627\u0644\u0635\u0644\u0628 \u0627\u0644\u0645\u0642\u0627\u0648\u0645 \u0644\u0644\u0635\u062f\u0623.',
        'ladder_pick':'\u0633\u0644\u0645 \u0623\u0644\u0645\u0646\u064a\u0648\u0645 \u0628\u062f\u0631\u062c\u0627\u062a \u0645\u0627\u0646\u0639\u0629 \u0644\u0644\u0627\u0646\u0632\u0644\u0627\u0642 \u0648\u0642\u062f\u0645 \u0645\u0637\u0627\u0637\u064a\u0629 \u0648\u062e\u0637\u0627\u0641\u064a\u0646 \u0639\u0644\u0648\u064a\u064a\u0646',
        'deck':'\u0633\u0637\u062d \u0627\u0644\u0633\u0631\u064a\u0631 \u0648\u0627\u0644\u0634\u0631\u0627\u0626\u062d', 'deck_spec':'\u0634\u0631\u0627\u0626\u062d \u0623\u0644\u0645\u0646\u064a\u0648\u0645 \u0645\u0647\u0648\u0627\u0629 \u0623\u0648 \u0646\u0638\u0627\u0645 \u0633\u0637\u062d \u0623\u0644\u0645\u0646\u064a\u0648\u0645 \u0645\u0635\u0645\u0645\u060c \u064a\u062d\u062f\u062f \u0627\u0644\u0645\u062e\u0637\u0637 \u0627\u0644\u0647\u0646\u062f\u0633\u064a \u0627\u0644\u0645\u0639\u062a\u0645\u062f \u0627\u0644\u062d\u062c\u0645 \u0648\u0627\u0644\u062a\u0628\u0627\u0639\u062f.',
        'deck_pick':'\u0634\u0631\u0627\u0626\u062d \u062f\u0639\u0645 \u0633\u0631\u064a\u0631 \u0623\u0644\u0645\u0646\u064a\u0648\u0645 \u0645\u0647\u0648\u0627\u0629 \u0645\u0646\u0627\u0633\u0628\u0629 \u0644\u0644\u0645\u0633\u0627\u0641\u0629 \u0648\u0627\u0644\u062d\u0645\u0644',
        'hardware':'\u0627\u0644\u0645\u062b\u0628\u062a\u0627\u062a \u0648\u0627\u0644\u062a\u0634\u0637\u064a\u0628', 'hardware_spec':'\u0628\u0631\u0627\u063a\u064a \u0648\u0648\u0627\u0634\u0631\u0627\u062a \u0647\u064a\u0643\u0644\u064a\u0629 \u0645\u0646\u0627\u0633\u0628\u0629 \u0644\u0644\u0647\u064a\u0643\u0644\u061b \u0637\u0644\u0627\u0621 \u0628\u0648\u062f\u0631\u0629 \u0644\u0644\u062d\u062f\u064a\u062f \u0648\u062d\u0645\u0627\u064a\u0629 \u062d\u0648\u0627\u0641 \u0627\u0644\u062e\u0634\u0628.',
        'hardware_pick':'\u0628\u0631\u0627\u063a\u064a \u0648\u0648\u0627\u0634\u0631\u0627\u062a \u0645\u0646 \u0627\u0644\u0635\u0644\u0628 \u0627\u0644\u0645\u0642\u0627\u0648\u0645 + \u0635\u0648\u0627\u0645\u064a\u0644 \u0642\u0641\u0644 \u0644\u0644\u062b\u0642\u0648\u0628 \u0627\u0644\u0645\u0648\u062c\u0648\u062f\u0629'
    }
}

BUILD_TEXT = {
    'en': {
        'button':'Build', 'title':'Build the frame',
        'intro':'Step-by-step assembly order for a lightweight aluminum-alloy bunk-bed frame. This is a process guide, not a fabrication drawing: an engineer must specify alloy, member sizes, wall thickness, connections, openings and rated loads before cutting material.',
        'steps':[
            ('Approve the frame design','Have a qualified structural engineer prepare and approve a dimensioned drawing and cut list. It must specify tube section and wall thickness, connection details, bracing, weld or bolt requirements and intended loads.'),
            ('Prepare and label the aluminum','Use the approved cut list to prepare the aluminum-alloy members for the posts, long side rails, end rails, deck crossmembers, ladder supports and specified braces. Label each piece, deburr edges and check lengths.'),
            ('Build the two end frames','On a flat jig, position the corner posts and the upper and lower end rails. Clamp them square, measure both diagonals, then tack the joints. Recheck alignment before completing approved welds.'),
            ('Connect the long sides','Join the two end frames with the upper and lower long rails. Fit the mattress-deck crossmembers and center support shown in the approved drawing. Tack the assembly, check level, width and diagonals, then finish the specified joints.'),
            ('Install the bracing','Add only the cross-braces or gussets shown in the engineering drawing. They prevent the tall frame from racking. Have a qualified fabricator complete and inspect structural welds or install the specified rated bolts.'),
            ('Fit the ladder and guardrails','Attach the ladder mounts and upper guardrails at their approved locations. Check that the ladder is secure and that the guardrails, mattress foundation and openings meet the applicable bunk-bed requirements.'),
            ('Inspect before coating','Check the frame for twist, level, sharp edges, incomplete joints and loose fasteners. Have the structural connections inspected and any required testing completed before paint or powder coat can hide defects.'),
            ('Protect and assemble','Clean and coat the inspected steel, protect exposed tube ends as specified, then assemble with the approved fasteners. Recheck alignment and fasteners after assembly; do not use the bed until the design and required safety checks are approved.')
        ],
        'standard':'Review the applicable bunk-bed safety requirements before fabrication. Open CPSC guidance',
        'amazon':'Material photos are examples; Amazon buttons in the Material view search for supplies. They do not establish a structural grade or fit.'
    },
    'ar': {
        'button':'\u0627\u0644\u0628\u0646\u0627\u0621', 'title':'\u0628\u0646\u0627\u0621 \u0627\u0644\u0647\u064a\u0643\u0644',
        'intro':'\u062a\u0631\u062a\u064a\u0628 \u062e\u0637\u0648\u0627\u062a \u062a\u062c\u0645\u064a\u0639 \u0647\u064a\u0643\u0644 \u0633\u0631\u064a\u0631 \u0637\u0628\u0642\u064a\u0646 \u0645\u0639\u062f\u0646\u064a. \u0647\u0630\u0627 \u062f\u0644\u064a\u0644 \u0644\u062a\u0631\u062a\u064a\u0628 \u0627\u0644\u0639\u0645\u0644 \u0648\u0644\u064a\u0633 \u0645\u062e\u0637\u0637 \u062a\u0635\u0646\u064a\u0639: \u064a\u062c\u0628 \u0623\u0646 \u064a\u062d\u062f\u062f \u0645\u0647\u0646\u062f\u0633 \u0645\u0624\u0647\u0644 \u0645\u0642\u0627\u0633\u0627\u062a \u0627\u0644\u0642\u0637\u0639 \u0648\u0633\u0645\u0643 \u0627\u0644\u062c\u062f\u0627\u0631 \u0648\u0627\u0644\u0648\u0635\u0644\u0627\u062a \u0648\u0627\u0644\u0644\u062d\u0627\u0645 \u0648\u0627\u0644\u0641\u062a\u062d\u0627\u062a \u0648\u0627\u0644\u0623\u062d\u0645\u0627\u0644 \u0627\u0644\u0645\u0639\u062a\u0645\u062f\u0629 \u0642\u0628\u0644 \u0642\u0635 \u0627\u0644\u0645\u0639\u062f\u0646.',
        'steps':[
            ('\u0627\u0639\u062a\u0645\u0627\u062f \u062a\u0635\u0645\u064a\u0645 \u0627\u0644\u0647\u064a\u0643\u0644','\u064a\u0639\u062f \u0645\u0647\u0646\u062f\u0633 \u0625\u0646\u0634\u0627\u0626\u064a \u0645\u0624\u0647\u0644 \u0645\u062e\u0637\u0637\u0627\u064b \u0645\u0628\u0639\u062f\u0627\u062a \u0648\u0642\u0627\u0626\u0645\u0629 \u0642\u0637\u0639 \u0645\u0639\u062a\u0645\u062f\u0629. \u064a\u062d\u062f\u062f\u0627\u0646 \u0645\u0642\u0637\u0639 \u0627\u0644\u0623\u0646\u0628\u0648\u0628 \u0648\u0633\u0645\u0643\u0647 \u0648\u0627\u0644\u0648\u0635\u0644\u0627\u062a \u0648\u0627\u0644\u062f\u0639\u0627\u0645\u0627\u062a \u0648\u0627\u0644\u0644\u062d\u0627\u0645 \u0623\u0648 \u0627\u0644\u0628\u0631\u0627\u063a\u064a \u0648\u0627\u0644\u0623\u062d\u0645\u0627\u0644.'),
            ('\u062a\u062c\u0647\u064a\u0632 \u0627\u0644\u0645\u0639\u062f\u0646 \u0648\u062a\u0631\u0642\u064a\u0645\u0647','\u0642\u0635 \u0627\u0644\u0623\u0646\u0628\u0648\u0628 \u0627\u0644\u0645\u0631\u0628\u0639 \u0648\u0641\u0642 \u0642\u0627\u0626\u0645\u0629 \u0627\u0644\u0642\u0637\u0639 \u0627\u0644\u0645\u0639\u062a\u0645\u062f\u0629 \u0644\u0644\u0623\u0639\u0645\u062f\u0629 \u0648\u0627\u0644\u0639\u0648\u0627\u0631\u0636 \u0627\u0644\u0637\u0648\u064a\u0644\u0629 \u0648\u0627\u0644\u0639\u0631\u0636\u064a\u0629 \u0648\u062f\u0639\u0627\u0645\u0627\u062a \u0627\u0644\u0633\u0631\u064a\u0631 \u0648\u0627\u0644\u0633\u0644\u0645. \u0636\u0639 \u0639\u0644\u0627\u0645\u0629 \u0639\u0644\u0649 \u0643\u0644 \u0642\u0637\u0639\u0629\u060c \u0648\u0623\u0632\u0644 \u0627\u0644\u062d\u0648\u0627\u0641 \u0627\u0644\u062d\u0627\u062f\u0629 \u0648\u062a\u062d\u0642\u0642 \u0645\u0646 \u0627\u0644\u0637\u0648\u0644.'),
            ('\u062a\u062c\u0645\u064a\u0639 \u0625\u0637\u0627\u0631\u064a \u0627\u0644\u0637\u0631\u0641\u064a\u0646','\u0636\u0639 \u0627\u0644\u0623\u0639\u0645\u062f\u0629 \u0648\u0639\u0648\u0627\u0631\u0636 \u0627\u0644\u0633\u0631\u064a\u0631 \u0627\u0644\u0639\u0644\u0648\u064a \u0648\u0627\u0644\u0633\u0641\u0644\u064a \u0639\u0644\u0649 \u0633\u0637\u062d \u0645\u0633\u062a\u0648. \u062b\u0628\u062a\u0647\u0627 \u0648\u0642\u0633 \u0642\u0637\u0631\u064a \u0643\u0644 \u0625\u0637\u0627\u0631 \u0644\u0644\u062a\u0623\u0643\u062f \u0645\u0646 \u0627\u0644\u062a\u0631\u0628\u064a\u0639\u060c \u062b\u0645 \u0646\u0642\u0637 \u0627\u0644\u0644\u062d\u0627\u0645 \u0648\u0623\u0639\u062f \u0627\u0644\u0642\u064a\u0627\u0633 \u0642\u0628\u0644 \u0627\u0644\u0644\u062d\u0627\u0645 \u0627\u0644\u0646\u0647\u0627\u0626\u064a.'),
            ('\u0631\u0628\u0637 \u0627\u0644\u062c\u0627\u0646\u0628\u064a\u0646 \u0627\u0644\u0637\u0648\u064a\u0644\u064a\u0646','\u0631\u0628\u0637 \u0625\u0637\u0627\u0631\u064a \u0627\u0644\u0637\u0631\u0641 \u0628\u0627\u0644\u0639\u0648\u0627\u0631\u0636 \u0627\u0644\u0639\u0644\u0648\u064a\u0629 \u0648\u0627\u0644\u0633\u0641\u0644\u064a\u0629. \u0631\u0643\u0628 \u0639\u0648\u0627\u0631\u0636 \u062d\u0645\u0644 \u0627\u0644\u0645\u0631\u062a\u0628\u0629 \u0648\u0627\u0644\u062f\u0639\u0627\u0645\u0629 \u0627\u0644\u0648\u0633\u0637\u064a\u0629 \u062d\u0633\u0628 \u0627\u0644\u0645\u062e\u0637\u0637. \u062a\u062d\u0642\u0642 \u0645\u0646 \u0627\u0644\u0627\u0633\u062a\u0648\u0627\u0621 \u0648\u0627\u0644\u0639\u0631\u0636 \u0648\u0627\u0644\u0623\u0642\u0637\u0627\u0631.'),
            ('\u062a\u0631\u0643\u064a\u0628 \u0627\u0644\u062f\u0639\u0627\u0645\u0627\u062a','\u0636\u0639 \u0627\u0644\u062f\u0639\u0627\u0645\u0627\u062a \u0627\u0644\u0639\u0631\u0636\u064a\u0629 \u0623\u0648 \u0627\u0644\u0642\u0637\u0631\u064a\u0629 \u0627\u0644\u0645\u062d\u062f\u062f\u0629 \u0641\u0642\u0637 \u0641\u064a \u0627\u0644\u0645\u062e\u0637\u0637. \u064a\u0643\u0645\u0644 \u0648\u064a\u0641\u062d\u0635 \u0644\u062d\u0627\u0645 \u0627\u0644\u0648\u0635\u0644\u0627\u062a \u0627\u0644\u0647\u064a\u0643\u0644\u064a\u0629 \u0644\u062d\u0627\u0645 \u0645\u0624\u0647\u0644\u060c \u0623\u0648 \u062a\u0631\u0643\u0628 \u0627\u0644\u0628\u0631\u0627\u063a\u064a \u0627\u0644\u0645\u0639\u062a\u0645\u062f\u0629.'),
            ('\u062a\u0631\u0643\u064a\u0628 \u0627\u0644\u0633\u0644\u0645 \u0648\u0627\u0644\u062d\u0648\u0627\u062c\u0632','\u062b\u0628\u062a \u062d\u0648\u0627\u0645\u0644 \u0627\u0644\u0633\u0644\u0645 \u0648\u062d\u0648\u0627\u062c\u0632 \u0627\u0644\u0637\u0627\u0628\u0642 \u0627\u0644\u0639\u0644\u0648\u064a \u0641\u064a \u0627\u0644\u0645\u0648\u0627\u0642\u0639 \u0627\u0644\u0645\u0639\u062a\u0645\u062f\u0629. \u062a\u062d\u0642\u0642 \u0645\u0646 \u062a\u062b\u0628\u064a\u062a \u0627\u0644\u0633\u0644\u0645 \u0648\u0645\u0637\u0627\u0628\u0642\u0629 \u0627\u0644\u062d\u0648\u0627\u062c\u0632 \u0648\u0627\u0644\u0641\u062a\u062d\u0627\u062a \u0644\u0644\u0645\u062a\u0637\u0644\u0628\u0627\u062a \u0627\u0644\u0645\u0639\u0645\u0648\u0644 \u0628\u0647\u0627.'),
            ('\u0641\u062d\u0635 \u0627\u0644\u0647\u064a\u0643\u0644 \u0642\u0628\u0644 \u0627\u0644\u0637\u0644\u0627\u0621','\u0627\u0641\u062d\u0635 \u0627\u0644\u0627\u0644\u062a\u0648\u0627\u0621 \u0648\u0627\u0644\u0627\u0633\u062a\u0648\u0627\u0621 \u0648\u0627\u0644\u062d\u0648\u0627\u0641 \u0627\u0644\u062d\u0627\u062f\u0629 \u0648\u0627\u0644\u0648\u0635\u0644\u0627\u062a \u0648\u0627\u0644\u0645\u062b\u0628\u062a\u0627\u062a. \u064a\u062c\u0628 \u0625\u0643\u0645\u0627\u0644 \u0641\u062d\u0635 \u0627\u0644\u0648\u0635\u0644\u0627\u062a \u0648\u0627\u0644\u0627\u062e\u062a\u0628\u0627\u0631\u0627\u062a \u0627\u0644\u0644\u0627\u0632\u0645\u0629 \u0642\u0628\u0644 \u0627\u0644\u062f\u0647\u0627\u0646 \u0623\u0648 \u0637\u0644\u0627\u0621 \u0627\u0644\u0628\u0648\u062f\u0631\u0629.'),
            ('\u0627\u0644\u062d\u0645\u0627\u064a\u0629 \u0648\u0627\u0644\u062a\u062c\u0645\u064a\u0639','\u0646\u0638\u0641 \u0627\u0644\u062d\u062f\u064a\u062f \u0648\u0627\u062f\u0647\u0646\u0647 \u0628\u0639\u062f \u0627\u0644\u0641\u062d\u0635\u060c \u0648\u0627\u062d\u0645 \u0646\u0647\u0627\u064a\u0627\u062a \u0627\u0644\u0623\u0646\u0627\u0628\u064a\u0628 \u0648\u0641\u0642 \u0627\u0644\u062a\u0635\u0645\u064a\u0645. \u062c\u0645\u0639 \u0627\u0644\u0647\u064a\u0643\u0644 \u0628\u0627\u0644\u0645\u062b\u0628\u062a\u0627\u062a \u0627\u0644\u0645\u0639\u062a\u0645\u062f\u0629\u060c \u0648\u0623\u0639\u062f \u0641\u062d\u0635 \u0627\u0644\u0645\u062d\u0627\u0630\u0627\u0629 \u0648\u0627\u0644\u0645\u062b\u0628\u062a\u0627\u062a. \u0644\u0627 \u062a\u0633\u062a\u062e\u062f\u0645 \u0627\u0644\u0633\u0631\u064a\u0631 \u0642\u0628\u0644 \u0627\u0639\u062a\u0645\u0627\u062f \u0627\u0644\u062a\u0635\u0645\u064a\u0645 \u0648\u0627\u0644\u0641\u062d\u0648\u0635 \u0627\u0644\u0644\u0627\u0632\u0645\u0629.')
        ],
        'standard':'\u0631\u0627\u062c\u0639 \u0645\u062a\u0637\u0644\u0628\u0627\u062a \u0633\u0644\u0627\u0645\u0629 \u0627\u0644\u0623\u0633\u0631\u0651\u0629 \u0627\u0644\u0637\u0628\u0642\u064a\u0629 \u0627\u0644\u0645\u0639\u0645\u0648\u0644 \u0628\u0647\u0627 \u0642\u0628\u0644 \u0627\u0644\u062a\u0635\u0646\u064a\u0639. \u0625\u0631\u0634\u0627\u062f\u0627\u062a CPSC',
        'amazon':'\u0635\u0648\u0631 \u0627\u0644\u0645\u0648\u0627\u062f \u062a\u0648\u0636\u064a\u062d\u064a\u0629. \u0623\u0632\u0631\u0627\u0631 Amazon \u0641\u064a \u0634\u0627\u0634\u0629 \u0627\u0644\u0645\u0648\u0627\u062f \u062a\u0628\u062d\u062b \u0639\u0646 \u0645\u0648\u0627\u062f \u0623\u0648\u0644\u064a\u0629\u060c \u0648\u0644\u0627 \u062a\u0624\u0643\u062f \u062f\u0631\u062c\u062a\u0647\u0627 \u0627\u0644\u0647\u064a\u0643\u0644\u064a\u0629 \u0623\u0648 \u0645\u0644\u0627\u0621\u0645\u062a\u0647\u0627.'
    }
}

STATUS_LABELS = {
    'en': {'target':'Reference', 'provisional':'Provisional', 'verified':'Verified'},
    'ar': {
        'target':'\u0645\u0631\u062c\u0639',
        'provisional':'\u0645\u0624\u0642\u062a',
        'verified':'\u0645\u062a\u062d\u0642\u0642',
    },
}

@dataclass
class ModelRow:
    db: Path
    ident: int
    name: str
    urdf: Path
    thumbnail: Path | None

class ModelView(QLabel):
    """Image viewport that accepts mouse and touch taps for component picking."""
    def __init__(self, picked, dragged, double_picked=None, pressed=None, parent=None):
        super().__init__(parent); self.picked=picked; self.dragged=dragged; self.double_picked=double_picked or picked; self.pressed=pressed; self.segmentation=None; self.drag_position=None; self._pending_pick=None; self._dragged=False; self._double_click=False; self._touch_double=False; self._touch_moved=False
        self._click_timer=QTimer(self); self._click_timer.setSingleShot(True); self._click_timer.setInterval(QApplication.doubleClickInterval()); self._click_timer.timeout.connect(self._deliver_pending_pick)
        self.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setToolTip('Single-click a movable part to open or close it; double-click a wood or bedding surface to change its finish or color.')
    def _deliver_pending_pick(self):
        if self._pending_pick is not None:
            point=self._pending_pick; self._pending_pick=None; self.picked(point[0],point[1])
    def mousePressEvent(self,event):
        self.drag_position=event.position(); self._dragged=False
        if self.pressed: self.pressed(event.position().x(),event.position().y())
        event.accept()
    def mouseDoubleClickEvent(self,event):
        self._click_timer.stop(); self._pending_pick=None; self._double_click=True
        point=event.position(); self.double_picked(point.x(),point.y()); event.accept()
    def mouseMoveEvent(self,event):
        if self.drag_position is not None:
            delta=event.position()-self.drag_position
            if abs(delta.x())+abs(delta.y())>QApplication.startDragDistance(): self._dragged=True; self._click_timer.stop(); self._pending_pick=None
            self.dragged(delta.x(),delta.y()); self.drag_position=event.position()
        event.accept()
    def mouseReleaseEvent(self,event):
        point=event.position(); self.drag_position=None
        if self._double_click: self._double_click=False
        elif not self._dragged:
            self._pending_pick=(point.x(),point.y()); self._click_timer.start()
        self._dragged=False; event.accept()
    def event(self,event):
        if event.type() in (QEvent.Type.TouchBegin,QEvent.Type.TouchUpdate,QEvent.Type.TouchEnd) and event.points():
            p=event.points()[0].position()
            if event.type()==QEvent.Type.TouchBegin:
                self._touch_double=self._click_timer.isActive();
                if self._touch_double: self._click_timer.stop(); self._pending_pick=None
                if self.pressed: self.pressed(p.x(),p.y())
                self.drag_position=p; self._touch_moved=False
            elif event.type()==QEvent.Type.TouchUpdate and self.drag_position is not None:
                delta=p-self.drag_position
                if abs(delta.x())+abs(delta.y())>QApplication.startDragDistance(): self._touch_moved=True; self._click_timer.stop(); self._pending_pick=None
                self.dragged(delta.x(),delta.y()); self.drag_position=p
            else:
                self.drag_position=None
                if self._touch_double and not self._touch_moved: self.double_picked(p.x(),p.y())
                elif not self._touch_moved: self._pending_pick=(p.x(),p.y()); self._click_timer.start()
                self._touch_double=False; self._touch_moved=False
            event.accept(); return True
        return super().event(event)

class DraggableSceneObject(QLabel):
    """A separate reference object that can be positioned and rotated over the live model view."""
    def __init__(self, source, selected, position_changed=None, parent=None):
        super().__init__(parent); self.source=QPixmap(str(source)); self.selected=selected; self.position_changed=position_changed; self.rotation_x=0; self.rotation_y=0; self.rotation_z=0; self.scale_factor=1.0; self.drag_offset=None; self.turn_x=None; self.touch_points=[]; self.tap_start=None; self.moved=False
        self.setToolTip('Tap to select, then use the existing Rotate X/Y/Z toolbar controls. Drag to move.')
        self.setAccessibleName('Movable ladder reference')
        self.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True); self.setCursor(Qt.CursorShape.OpenHandCursor)
        self._redraw()
    def _redraw(self):
        if self.source.isNull(): return
        transform=QTransform(); transform.shear(math.sin(math.radians(self.rotation_y))*0.32,math.sin(math.radians(self.rotation_x))*0.32)
        transform.scale(self.scale_factor*max(0.35,abs(math.cos(math.radians(self.rotation_y)))),self.scale_factor*max(0.35,abs(math.cos(math.radians(self.rotation_x)))))
        pixmap=self.source.transformed(transform.rotate(self.rotation_z),Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(pixmap); self.resize(pixmap.size())
    def _move_to(self, point):
        if self.drag_offset is None: return
        parent=self.parentWidget(); x=round(point.x()-self.drag_offset.x()); y=round(point.y()-self.drag_offset.y())
        self.move(max(0,min(parent.width()-self.width(),x)),max(0,min(parent.height()-self.height(),y)))
        if self.position_changed: self.position_changed()
    def mousePressEvent(self,event):
        self.tap_start=event.position(); self.moved=False
        if event.button()==Qt.MouseButton.RightButton: self.turn_x=event.position().x()
        else:
            self.drag_offset=event.position(); self.setCursor(Qt.CursorShape.ClosedHandCursor)
        event.accept()
    def mouseMoveEvent(self,event):
        if self.tap_start and (event.position()-self.tap_start).manhattanLength()>5: self.moved=True
        if self.turn_x is not None:
            delta=event.position().x()-self.turn_x; self.turn_x=event.position().x(); self.rotation_z=(self.rotation_z+delta)%360; self._redraw()
        else: self._move_to(event.position()+self.pos())
        event.accept()
    def mouseReleaseEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton and not self.moved: self.selected()
        self.drag_offset=None; self.turn_x=None; self.setCursor(Qt.CursorShape.OpenHandCursor); event.accept()
    def wheelEvent(self,event):
        self.rotation_z=(self.rotation_z+event.angleDelta().y()/8)%360; self._redraw(); event.accept()
    def rotate_axis(self,axis,amount=15):
        if axis=='x': self.rotation_x=(self.rotation_x+amount)%360
        elif axis=='y': self.rotation_y=(self.rotation_y+amount)%360
        else: self.rotation_z=(self.rotation_z+amount)%360
        self._redraw()
    def move_by(self,dx,dy):
        parent=self.parentWidget(); self.move(max(0,min(parent.width()-self.width(),round(self.x()+dx))),max(0,min(parent.height()-self.height(),round(self.y()+dy))))
        if self.position_changed: self.position_changed()
    def scale_by(self,factor):
        self.scale_factor=max(0.35,min(2.5,self.scale_factor*factor)); self._redraw()
        if self.position_changed: self.position_changed()
    def orient(self,view):
        self.rotation_x,self.rotation_y,self.rotation_z={'front':(0,0,0),'back':(0,0,180),'left':(0,90,0),'right':(0,270,0),'top':(90,0,0),'bottom':(270,0,0),'3d':(20,20,0)}.get(view,(0,0,0)); self._redraw()
        if self.position_changed: self.position_changed()
    def reset_transform(self):
        self.rotation_x=self.rotation_y=self.rotation_z=0; self.scale_factor=1.0; self._redraw()
        if self.position_changed: self.position_changed()
    def event(self,event):
        if event.type() in (QEvent.Type.TouchBegin,QEvent.Type.TouchUpdate,QEvent.Type.TouchEnd):
            points=[point.position() for point in event.points()]
            if event.type()==QEvent.Type.TouchBegin and points: self.drag_offset=points[0]; self.touch_points=points; self.tap_start=points[0]; self.moved=False
            elif event.type()==QEvent.Type.TouchUpdate and points:
                if len(points)>=2 and len(self.touch_points)>=2:
                    previous=self.touch_points[:2]; current=points[:2]
                    old=math.degrees(math.atan2(previous[1].y()-previous[0].y(),previous[1].x()-previous[0].x()))
                    new=math.degrees(math.atan2(current[1].y()-current[0].y(),current[1].x()-current[0].x()))
                    self.rotation_z=(self.rotation_z+new-old)%360; self._redraw(); self.moved=True
                else:
                    if self.tap_start and (points[0]-self.tap_start).manhattanLength()>5: self.moved=True
                    self._move_to(points[0]+self.pos())
                self.touch_points=points
            elif event.type()==QEvent.Type.TouchEnd:
                if points and not self.moved: self.selected()
                self.drag_offset=None; self.touch_points=[]
            event.accept(); return True
        return super().event(event)

class AxisGizmoHandle(QWidget):
    """Yellow in-canvas handle for the existing Rotate X/Y/Z controls."""
    def __init__(self, dropped, parent=None):
        super().__init__(parent); self.dropped=dropped; self.axis='Z'; self.drag_start=None
        self.setFixedSize(58,58); self.setCursor(Qt.CursorShape.SizeAllCursor); self.setToolTip('Drag this yellow handle onto an object to select it for this axis operation.'); self.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
    def set_axis(self,axis): self.axis=axis; self.update()
    def paintEvent(self,event):
        painter=QPainter(self); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor(20,25,32,210)); painter.setPen(QPen(QColor('#ffd429'),2)); painter.drawEllipse(self.rect().adjusted(2,2,-2,-2))
        pen=QPen(QColor('#ffd429'),4); pen.setCapStyle(Qt.PenCapStyle.RoundCap); painter.setPen(pen)
        if self.axis=='X':
            painter.drawLine(10,29,45,29); painter.drawLine(45,29,37,22); painter.drawLine(45,29,37,36)
        elif self.axis=='Y':
            painter.drawLine(29,45,29,10); painter.drawLine(29,10,22,18); painter.drawLine(29,10,36,18)
        else:
            painter.drawArc(12,12,34,34,35*16,285*16); painter.drawLine(42,17,47,8); painter.drawLine(42,17,33,14)
        font=painter.font(); font.setBold(True); font.setPointSize(10); painter.setFont(font); painter.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,self.axis)
        painter.end()
    def _move_by(self,delta):
        parent=self.parentWidget(); self.move(max(0,min(parent.width()-self.width(),round(self.x()+delta.x()))),max(0,min(parent.height()-self.height(),round(self.y()+delta.y()))))
    def mousePressEvent(self,event): self.drag_start=event.position(); event.accept()
    def mouseMoveEvent(self,event):
        if self.drag_start is not None:
            self._move_by(event.position()-self.drag_start)
        event.accept()
    def mouseReleaseEvent(self,event):
        self.drag_start=None; self.dropped(self.axis,self.geometry()); event.accept()
    def event(self,event):
        if event.type() in (QEvent.Type.TouchBegin,QEvent.Type.TouchUpdate,QEvent.Type.TouchEnd):
            points=event.points()
            if event.type()==QEvent.Type.TouchBegin and points: self.drag_start=points[0].position()
            elif event.type()==QEvent.Type.TouchUpdate and points and self.drag_start is not None:
                point=points[0].position(); self._move_by(point-self.drag_start)
            elif event.type()==QEvent.Type.TouchEnd:
                self.drag_start=None; self.dropped(self.axis,self.geometry())
            event.accept(); return True
        return super().event(event)

class BuildStepDiagram(QWidget):
    """Keeps a supplied 3D build-stage image at its natural aspect ratio."""
    def __init__(self, step, source, parent=None):
        super().__init__(parent); self.step=step; self.source=source; self.setMinimumSize(245,205)
    def paintEvent(self,event):
        p=QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing); r=self.rect().adjusted(10,10,-10,-10)
        p.fillRect(r,QColor('#f8fbff')); p.setPen(QPen(QColor('#0b3970'),3)); p.drawRoundedRect(r,8,8)
        image_rect=r.adjusted(7,7,-7,-7)
        if self.source and not self.source.isNull():
            image=self.source.scaled(image_rect.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
            p.drawPixmap(image_rect.x()+(image_rect.width()-image.width())//2,image_rect.y()+(image_rect.height()-image.height())//2,image)
        else: p.fillRect(image_rect,QColor('#dce7f2'))
        p.setBrush(QColor('#0b3970')); p.setPen(Qt.PenStyle.NoPen); p.drawEllipse(r.x()+10,r.y()+10,34,34)
        p.setPen(QPen(Qt.GlobalColor.white)); font=p.font(); font.setBold(True); font.setPointSize(12); p.setFont(font); p.drawText(r.x()+10,r.y()+10,34,34,Qt.AlignmentFlag.AlignCenter,f'{self.step:02d}')
        p.end()

STYLE = """
QMainWindow { background: #eaf0f8; }
QWidget { font-family: 'Segoe UI'; font-size: 13px; color: #142540; }
QFrame#header { background: #081d3c; border-radius: 9px; }
QLabel#appTitle { color: white; font-size: 23px; font-weight: 700; padding: 4px 12px; }
QToolButton#headerButton { background: #152d50; color: white; border: 1px solid #425978;
  border-radius: 6px; padding: 8px 14px; font-weight: 700; }
QToolButton#headerButton:hover { background: #075eef; }
QToolButton#headerButton:checked { background: #075eef; border-color: #8bbcff; }
QToolButton#headerButton { min-width: 38px; }
QComboBox#categoryCombo { background: #152d50; color: white; border: 1px solid #425978; border-radius: 6px; padding: 7px 26px 7px 10px; font-weight: 700; }
QComboBox#categoryCombo QAbstractItemView { background: #f7faff; color: #142540; selection-background-color: #075eef; }
QFrame#stage { background: #000000; border: 1px solid #233c5f; border-radius: 9px; }
QFrame#materialsPage { background: #edf3fa; border: 1px solid #bac9dc; border-radius: 8px; }
QLabel#materialsHeading { color: #102847; font-size: 23px; font-weight: 800; }
QLabel#materialsIntro { color: #415672; font-size: 13px; }
QFrame#materialCard { background: white; border: 1px solid #cfdae8; border-radius: 9px; }
QLabel#materialName { color: #17385f; font-size: 16px; font-weight: 800; }
QLabel#materialSpec { color: #354b65; }
QLabel#materialPick { color: #07376d; background: #e5f1ff; border: 1px solid #a8c8eb; border-radius: 5px; padding: 5px 7px; font-weight: 700; }
QLabel#materialMismatch { color: #78350f; background: #fff3df; border: 1px solid #e9bb72; border-radius: 5px; padding: 5px 7px; font-weight: 700; }
QLabel#materialImage { background: #e7edf4; border: 1px solid #aab9c9; border-radius: 6px; min-width: 108px; max-width: 108px; min-height: 82px; max-height: 82px; }
QFrame#viewToolbar { background: transparent; }
QFrame#dimensionPanel { background: #050505; border: 1px solid #425978; border-radius: 8px; }
QLabel#dimensionTitle { color: white; font-size: 16px; font-weight: 800; padding: 3px; }
QLabel#dimensionValue { color: #e8eef6; background: #101820; border: 1px solid #35455b; border-radius: 5px; padding: 8px; }
QScrollArea#dimensionScroll { background: #050505; border: none; }
QToolButton#viewButton { background: #142d50; color: white; border: 1px solid #45617f; border-radius: 6px; min-width: 48px; min-height: 48px; padding: 2px; font-size: 20px; font-weight: 700; }
QToolButton#viewButton:hover { background: #075eef; border-color: #8bbcff; }
QToolButton#viewButton:checked { background: #075eef; border-color: #8bbcff; }
QToolButton#modelCard { background: #f7faff; border: 2px solid #506b8c; border-radius: 7px; padding: 4px; color: #142540; font-weight: 700; }
QToolButton#modelCard:hover { border-color: #075eef; background: #e5f1ff; }
QToolButton#modelCard:checked { border-color: #075eef; background: #d6e9ff; color: #07376d; }
QLabel#modelTitle { color: white; font-size: 19px; font-weight: 700; padding: 3px 8px; }
QGroupBox { color: #08752c; font-size: 15px; font-weight: 800; background: #f7faff;
  border: 1px solid #b7c9e1; border-radius: 7px; margin-top: 22px; padding: 9px 8px 8px 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; color: white; background: #0b3970;
  border-radius: 4px; padding: 3px 10px; }
QFrame#jointRow { background: white; border: 1px solid #c7d4e3; border-radius: 6px; }
QLabel#jointTitle { color: #16345b; font-weight: 700; }
QPushButton { background: #9cc9f5; color: #102847; border: 1px solid #608fbe; border-radius: 6px;
  padding: 7px 10px; font-weight: 650; }
QPushButton:hover { background: #c7e1ff; border-color: #075eef; }
QPushButton:checked, QPushButton[role="primary"] { background: #075eef; color: white; }
QPushButton[role="stop"] { background: #c71f32; color: white; }
QPushButton:disabled { color: #687b94; background: #d8e1ec; }
QListWidget { background: white; border: 1px solid #b7c9e1; border-radius: 6px; padding: 4px; }
QListWidget::item { padding: 9px 6px; border-radius: 5px; }
QListWidget::item:selected { background: #075eef; color: white; }
QSlider::groove:horizontal { height: 5px; background: #aabbd1; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #075eef; border-radius: 2px; }
QSlider::handle:horizontal { width: 15px; background: #075eef; border-radius: 7px; margin: -5px 0; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: #e4ebf4; width: 10px; margin: 2px; border-radius: 5px; }
QScrollBar::handle:vertical { background: #8ba6c6; min-height: 28px; border-radius: 5px; }
QFrame#footer { background: #f7faff; border: 1px solid #b7c9e1; border-radius: 8px; }
QLabel#statusLabel { color: #9b241b; font-weight: 700; padding: 3px 8px; }
QMenu { background: #f7faff; border: 1px solid #b7c9e1; padding: 4px; }
QMenu::item { padding: 7px 24px; border-radius: 4px; }
QMenu::item:selected { color: white; background: #075eef; }
"""

class Viewer(QMainWindow):
    def __init__(self, roots):
        super().__init__(); self.root=Path(__file__).resolve().parents[1]; self.roots=[Path(x) for x in roots]
        app=QApplication.instance()
        if app: app.setDoubleClickInterval(min(app.doubleClickInterval(),300))
        self.language=self._language(); self.render_scale=self._render_scale(); self.animation_seconds=self._animation_seconds(); self.rows=[]; self.visible_rows=[]; self.active=None; self.client=pb.connect(pb.DIRECT)
        self.body=None; self.scene_bodies={}; self.room_bodies=[]; self.room_colors={}; self.structure_bounds_cache=None; self.selected_scene_body=None; self.rotation_target='bed'; self.selected_color_link=None; self.selected_wood_link=None; self.wood_shapes_by_link={}; self.wood_texture_ids={}; self.metal_shapes_by_link={}; self.color_changed=False; self.joints=[]; self.link_indices={}; self.pick_joint_by_link={}; self.controls=[]; self.control_value_labels={}; self.camera_yaw=45; self.camera_pitch=-12; self.camera_roll=0; self.camera_dist=4.6; self.target=[0,0,1.1]
        self.timer=QTimer(self); self.timer.setTimerType(Qt.TimerType.PreciseTimer); self.timer.timeout.connect(self._animate); self.animations={}
        self.auto_rotation_axis=None; self.auto_rotation_body=None; self.axis_rotation_buttons={}; self._rotation_last_tick=0.0
        self.rotation_timer=QTimer(self); self.rotation_timer.setTimerType(Qt.TimerType.PreciseTimer); self.rotation_timer.setInterval(16); self.rotation_timer.timeout.connect(self._auto_rotate)
        self._build(); self.scan()
    def t(self,k): return TR[self.language].get(k,k)
    def _interaction_tooltip(self):
        if self.language=='ar':
            return '\u0627\u0646\u0642\u0631 \u0645\u0631\u0629 \u0644\u0641\u062a\u062d \u0627\u0644\u0623\u062c\u0632\u0627\u0621 \u0627\u0644\u0645\u062a\u062d\u0631\u0643\u0629 \u0623\u0648 \u0625\u063a\u0644\u0627\u0642\u0647\u0627\u060c \u0648\u0627\u0646\u0642\u0631 \u0645\u0631\u062a\u064a\u0646 \u0639\u0644\u0649 \u0627\u0644\u062e\u0634\u0628 \u0623\u0648 \u0627\u0644\u0642\u0645\u0627\u0634 \u0644\u062a\u063a\u064a\u064a\u0631 \u0627\u0644\u0644\u0648\u0646.'
        return 'Single-click a movable part to open or close it; double-click a wood or bedding surface to change its finish or color.'
    def _language(self):
        p=self.root/'config'/'.common-env'; vals={}
        if p.exists():
            for line in p.read_text(encoding='utf-8').splitlines():
                if '=' in line and not line.lstrip().startswith('#'):
                    k,v=line.split('=',1); vals[k.strip()]=v.strip()
        return vals.get('LANGUAGE','en') if vals.get('LANGUAGE','en') in ('en','ar') else 'en'
    def _render_scale(self):
        """Supersample TinyRenderer output before Qt downsamples it for a sharper viewport."""
        quality='high'
        try:
            for line in (self.root/'config'/'.common-env').read_text(encoding='utf-8').splitlines():
                if line.startswith('RENDER_QUALITY='): quality=line.split('=',1)[1].strip().lower()
        except Exception: pass
        return {'low':1.0,'medium':1.5,'high':2.0,'ultra':4.0}.get(quality,2.0)
    def _animation_seconds(self):
        """Read a bounded movement duration so slow frames cannot add extra delay."""
        duration_ms=1600
        try:
            for line in (self.root/'config'/'.common-env').read_text(encoding='utf-8').splitlines():
                if line.startswith('ANIMATION_MS='):
                    duration_ms=int(line.split('=',1)[1].strip())
                    break
        except (OSError, ValueError): pass
        return max(0.08,min(2.0,duration_ms/1000))
    def _build(self):
        self.setWindowTitle('Furniture 3D Viewer'); self.resize(1500,900); self.setMinimumSize(900,600)
        self.menuBar().hide()
        self.lib=QListWidget(); self.lib.currentRowChanged.connect(self.select_model)
        self.library_dialog=QDialog(self); self.library_dialog.setWindowTitle(self.t('library')); self.library_dialog.resize(420,480)
        lib_layout=QVBoxLayout(self.library_dialog); lib_layout.addWidget(self.lib,1)
        library_buttons=QHBoxLayout(); self.add_btn=QPushButton(); self.add_btn.setToolTip('Add SQLite furniture databases to the library'); self.add_btn.clicked.connect(self.add_databases); library_buttons.addWidget(self.add_btn)
        self.scan_btn=QPushButton(); self.scan_btn.setToolTip('Search a folder for furniture databases'); self.scan_btn.clicked.connect(self.scan_folder); library_buttons.addWidget(self.scan_btn); lib_layout.addLayout(library_buttons)
        self.move_group=QGroupBox(); self.move_layout=QVBoxLayout(self.move_group)
        self.controls_dialog=QDialog(self); self.controls_dialog.setWindowTitle(self.t('movement')); self.controls_dialog.resize(400,600)
        controls_scroll=QScrollArea(); controls_scroll.setWidgetResizable(True); controls_scroll.setWidget(self.move_group)
        QVBoxLayout(self.controls_dialog).addWidget(controls_scroll)
        self.dim_group=QGroupBox(); self.dims=QVBoxLayout(self.dim_group)
        self.dim_dialog=QDialog(self); self.dim_dialog.setWindowTitle(self.t('dimensions')); self.dim_dialog.resize(400,500)
        dim_scroll=QScrollArea(); dim_scroll.setWidgetResizable(True); dim_scroll.setWidget(self.dim_group)
        QVBoxLayout(self.dim_dialog).addWidget(dim_scroll)

        stage=QFrame(); stage.setObjectName('stage'); cl=QVBoxLayout(stage); cl.setContentsMargins(10,10,10,10); cl.setSpacing(8)
        view_row=QHBoxLayout(); view_row.setSpacing(12); cl.addLayout(view_row,1)
        self.view=ModelView(self.pick_component,self.drag_scene_object,lambda x,y:self.pick_component(x,y,double_click=True),self.begin_component_interaction); self.view.setMinimumSize(500,400); self.view.setToolTip(self._interaction_tooltip()); self.view.setStyleSheet('background:#000;border:0')
        self.axis_handle=AxisGizmoHandle(self._drop_axis_handle,self.view); self.axis_handle.hide()
        view_container=QWidget(); view_container_layout=QVBoxLayout(view_container); view_container_layout.setContentsMargins(0,0,0,0); view_container_layout.setSpacing(7)
        self.viewer_stack=QStackedWidget(); self.viewer_stack.addWidget(self.view); self.materials_page=self._make_materials_page(); self.viewer_stack.addWidget(self.materials_page); view_container_layout.addWidget(self.viewer_stack,1)
        self.model_cards_scroll=QScrollArea(); self.model_cards_scroll.setObjectName('modelCards'); self.model_cards_scroll.setFixedHeight(126); self.model_cards_scroll.setWidgetResizable(True); self.model_cards_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded); self.model_cards_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.model_cards_host=QWidget(); self.model_cards_layout=QHBoxLayout(self.model_cards_host); self.model_cards_layout.setContentsMargins(2,2,2,2); self.model_cards_layout.setSpacing(8); self.model_cards_layout.addStretch(1); self.model_cards_scroll.setWidget(self.model_cards_host); view_container_layout.addWidget(self.model_cards_scroll)
        toolbar=QFrame(); toolbar.setObjectName('viewToolbar'); tool_layout=QVBoxLayout(toolbar); tool_layout.setContentsMargins(0,0,0,0); tool_layout.setSpacing(7)
        dimension_panel=QFrame(); dimension_panel.setObjectName('dimensionPanel'); dimension_panel.setMinimumWidth(210); dimension_panel.setMaximumWidth(255)
        dp_layout=QVBoxLayout(dimension_panel); dp_layout.setContentsMargins(10,10,10,10); dp_layout.setSpacing(8)
        self.view_dim_title=QLabel(self.t('dimensions')); self.view_dim_title.setObjectName('dimensionTitle'); dp_layout.addWidget(self.view_dim_title)
        dim_content=QWidget(); dim_content.setStyleSheet('background:#050505;'); self.view_dims_layout=QVBoxLayout(dim_content); self.view_dims_layout.setContentsMargins(0,0,0,0); self.view_dims_layout.setSpacing(8); self.view_dims_layout.addStretch(1)
        view_dim_scroll=QScrollArea(); view_dim_scroll.setObjectName('dimensionScroll'); view_dim_scroll.setWidgetResizable(True); view_dim_scroll.setWidget(dim_content); dp_layout.addWidget(view_dim_scroll,1)
        view_tools=[('orbit','',lambda:self.rotate(15,0),'Rotate view'),
                    ('axis_z','',lambda:self.rotate(15,0),'Rotate around Z axis'),
                    ('axis_y','',lambda:self.rotate(0,15),'Rotate around Y axis'),
                    ('axis_x','',lambda:self.rotate(0,0,15),'Rotate around X axis'),
                    ('pan','',lambda:self.pan_view(0.15,0),'Pan view'),
                    ('zoom_in','',lambda:self.zoom(1/1.15),'Zoom in'),
                    ('zoom_out','',lambda:self.zoom(1.15),'Zoom out'),
                    ('front','',lambda:self.preset('front'),'Front view'),
                    ('side','',lambda:self.preset('left'),'Side view'),
                    ('top','',lambda:self.preset('top'),'Top view'),
                    ('color','',self.choose_color,'Change the finish of the selected wood, pillow or mattress'),
                    ('reset','',self.reset_model,'Reset view')]
        for icon,label,fn,tip in view_tools:
            button=QToolButton(); button.setObjectName('viewButton'); button.setText(label); button.setToolTip(tip)
            button.setAccessibleName(tip); button.setIcon(self._toolbar_icon(icon)); button.setIconSize(QSize(28,28))
            if icon in ('axis_x','axis_y','axis_z'):
                axis=icon[-1].upper(); button.setCheckable(True)
                button.clicked.connect(lambda checked,axis=axis:self._toggle_axis_rotation(axis,checked))
                self.axis_rotation_buttons[axis]=button
            else:
                button.clicked.connect(fn)
            tool_layout.addWidget(button)
        tool_layout.addStretch(1)
        presets=QComboBox(); presets.addItems(['3D view','Front','Back','Left','Right','Top','Bottom']); presets.setToolTip('Choose a view')
        presets.currentIndexChanged.connect(lambda i:self.preset(['3d','front','back','left','right','top','bottom'][i]) if i>=0 else None)
        tool_layout.addWidget(presets); view_row.addWidget(dimension_panel); view_row.addWidget(view_container,1); view_row.addWidget(toolbar)

        root=QWidget(); root_layout=QVBoxLayout(root); root_layout.setContentsMargins(10,9,10,8); root_layout.setSpacing(8)
        header=QFrame(); header.setObjectName('header'); header_layout=QHBoxLayout(header); header_layout.setContentsMargins(13,7,13,7)
        self.app_title=QLabel('Furniture Studio'); self.app_title.setObjectName('appTitle'); header_layout.addWidget(self.app_title)
        self.model_title=QLabel(self.t('empty')); self.model_title.setObjectName('modelTitle'); header_layout.addWidget(self.model_title)
        self.category_combo=QComboBox(); self.category_combo.setObjectName('categoryCombo'); self.category_combo.setMinimumWidth(150); self.category_combo.setToolTip('Filter the library by room category'); self.category_combo.currentIndexChanged.connect(self._category_changed); header_layout.addWidget(self.category_combo)
        header_layout.addStretch()
        self.material_btn=QToolButton(); self.material_btn.setObjectName('headerButton'); self.material_btn.setCheckable(True); self.material_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly); self.material_btn.setIcon(self._toolbar_icon('material')); self.material_btn.setIconSize(QSize(24,24)); self.material_btn.setToolTip('Show recommended construction materials'); self.material_btn.clicked.connect(self._toggle_materials); header_layout.addWidget(self.material_btn)
        self.build_dialog=self._make_build_dialog()
        self.build_btn=QToolButton(); self.build_btn.setObjectName('headerButton'); self.build_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly); self.build_btn.setIcon(self._toolbar_icon('build')); self.build_btn.setIconSize(QSize(24,24)); self.build_btn.clicked.connect(self._show_build_dialog); header_layout.addWidget(self.build_btn)
        self.language_btn=QToolButton(); self.language_btn.setObjectName('headerButton'); self.language_btn.setIcon(self._toolbar_icon('language')); self.language_btn.setIconSize(QSize(24,24)); self.language_btn.setToolTip('Change interface language'); self.language_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup); header_layout.addWidget(self.language_btn)
        self.print_btn=QToolButton(); self.print_btn.setObjectName('headerButton'); self.print_btn.setIcon(self._toolbar_icon('print')); self.print_btn.setIconSize(QSize(24,24)); self.print_btn.setToolTip('Print or export furniture views'); self.print_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup); header_layout.addWidget(self.print_btn)
        self.exit_btn=QToolButton(); self.exit_btn.setObjectName('headerButton'); self.exit_btn.setIcon(self._toolbar_icon('exit')); self.exit_btn.setIconSize(QSize(24,24)); self.exit_btn.setToolTip('Exit viewer'); self.exit_btn.setAccessibleName('Exit viewer'); self.exit_btn.clicked.connect(self.close); header_layout.addWidget(self.exit_btn)
        root_layout.addWidget(header); root_layout.addWidget(stage,1)
        footer=QFrame(); footer.setObjectName('footer'); footer_layout=QHBoxLayout(footer); footer_layout.setContentsMargins(10,5,10,5)
        self.status_label=QLabel(self.t('warning')); self.status_label.setObjectName('statusLabel'); footer_layout.addWidget(self.status_label,1)
        root_layout.addWidget(footer); self.setCentralWidget(root)
        self._menus()
    def _make_materials_page(self):
        words=MATERIAL_TEXT[self.language]
        page=QFrame(); page.setObjectName('materialsPage')
        outer=QVBoxLayout(page); outer.setContentsMargins(22,18,22,18); outer.setSpacing(12)
        title=QLabel(words['title']); title.setObjectName('materialsHeading'); outer.addWidget(title)
        intro=QLabel(words['intro']); intro.setObjectName('materialsIntro'); intro.setWordWrap(True); outer.addWidget(intro)
        scroll=QScrollArea(); scroll.setWidgetResizable(True); scroll.setStyleSheet('background:transparent;border:0')
        host=QWidget(); rows=QVBoxLayout(host); rows.setContentsMargins(2,4,8,4); rows.setSpacing(9)
        cards=[
            ('frame','frame_spec',0,'6061-T6 aluminum square tube 2 x 2 1/4 wall 8 ft 96 in structural'),
            ('front','front_spec',1,'18mm oak veneered cabinet plywood panel sheet'),
            ('box','box_spec',2,'12mm birch plywood 6mm plywood drawer bottom sheet'),
            ('ladder','ladder_spec',3,'aluminum ladder anti slip rungs rubber feet top hooks'),
            ('deck','deck_spec',4,'ventilated aluminum bed support slats'),
            ('hardware','hardware_spec',5,'stainless bolts flat washers nylon lock nuts')]
        sample_sheet=QPixmap(str(self.root/'assets'/'material-samples.png'))
        connection_sheet=QPixmap(str(self.root/'assets'/'aluminum-frame-connections-consistent.png'))
        tile_width=sample_sheet.width()//3 if not sample_sheet.isNull() else 0
        tile_height=sample_sheet.height()//2 if not sample_sheet.isNull() else 0
        for name,spec,tile,query in cards:
            card=QFrame(); card.setObjectName('materialCard')
            row=QHBoxLayout(card); row.setContentsMargins(12,10,12,10); row.setSpacing(13)
            material_image=QLabel(); material_image.setObjectName('materialImage'); material_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
            if name=='ladder' and not connection_sheet.isNull():
                panel_width=connection_sheet.width()//3; panel_index=2
                sample=connection_sheet.copy(panel_index*panel_width,0,panel_width,connection_sheet.height())
                material_image.setPixmap(sample.scaled(material_image.sizeHint(),Qt.AspectRatioMode.KeepAspectRatioByExpanding,Qt.TransformationMode.SmoothTransformation))
                material_image.setToolTip(words[name])
            elif tile_width and tile_height:
                sample=sample_sheet.copy((tile%3)*tile_width,(tile//3)*tile_height,tile_width,tile_height)
                material_image.setPixmap(sample.scaled(material_image.sizeHint(),Qt.AspectRatioMode.KeepAspectRatioByExpanding,Qt.TransformationMode.SmoothTransformation))
                material_image.setToolTip(words[name])
            row.addWidget(material_image,0,Qt.AlignmentFlag.AlignTop)
            info=QVBoxLayout(); info.setSpacing(4)
            heading=QLabel(words[name]); heading.setObjectName('materialName'); info.addWidget(heading)
            selected=QLabel(words['selected_label']+': '+words[name+'_pick']); selected.setObjectName('materialPick'); selected.setWordWrap(True); info.addWidget(selected)
            if name=='frame':
                connector=QLabel(words['selected_label']+': '+words['connector_pick']); connector.setObjectName('materialPick'); connector.setWordWrap(True); info.addWidget(connector)
                mismatch=QLabel(words['frame_mismatch']); mismatch.setObjectName('materialMismatch'); mismatch.setWordWrap(True); info.addWidget(mismatch)
            detail=QLabel(words[spec]); detail.setObjectName('materialSpec'); detail.setWordWrap(True); info.addWidget(detail)
            info.addStretch(1); row.addLayout(info,1)
            if name=='frame':
                searches=[(words['frame_search'],'https://www.amazon.com/s?k='+quote_plus(query),words['frame_pick']),(words['supplier_search'],'https://smithmetalshop.com/products/square-tube-aluminum-6061-t6',words['frame_pick']),(words['connector_search'],'https://www.amazon.com/s?k='+quote_plus('structural aluminum external corner gusset plate heavy duty'),words['connector_pick'])]
                search_column=QVBoxLayout(); search_column.setSpacing(6)
                for label,search_query,accessible_item in searches:
                    button=QPushButton(label); button.setToolTip(accessible_item); button.setAccessibleName(label+': '+accessible_item); button.clicked.connect(lambda checked=False,url=search_query:QDesktopServices.openUrl(QUrl(url))); search_column.addWidget(button)
                row.addLayout(search_column,0)
            else:
                button=QPushButton(words['search']); button.setToolTip(query); button.setAccessibleName(words['search']+': '+words[name+'_pick']); button.clicked.connect(lambda checked=False,q=query:QDesktopServices.openUrl(QUrl('https://www.amazon.com/s?k='+quote_plus(q))))
                row.addWidget(button,0,Qt.AlignmentFlag.AlignVCenter)
            rows.addWidget(card)
        rows.addStretch(1); scroll.setWidget(host); outer.addWidget(scroll,1)
        note=QLabel(words['note']); note.setWordWrap(True); note.setStyleSheet('color:#596b80;font-size:11px'); outer.addWidget(note)
        page.setLayoutDirection(Qt.RightToLeft if self.language=='ar' else Qt.LeftToRight)
        return page
    def _toggle_materials(self,checked):
        self.viewer_stack.setCurrentWidget(self.materials_page if checked else self.view)
    def _build_measurements(self):
        """Return only dimensions recorded with the selected model; never infer cut sizes."""
        if not self.active:
            return 'Select a model to load its recorded dimensions.' if self.language=='en' else '\u0627\u062e\u062a\u0631 \u0646\u0645\u0648\u0630\u062c\u0627\u064b \u0644\u0639\u0631\u0636 \u0623\u0628\u0639\u0627\u062f\u0647 \u0627\u0644\u0645\u0633\u062c\u0644\u0629.'
        try:
            c=sqlite3.connect('file:'+self.active.db.resolve().as_posix()+'?mode=ro',uri=True)
            rows=c.execute('SELECT COALESCE(t.label,d.dimension_key),d.value_text,d.unit FROM dimensions d LEFT JOIN dimension_text t ON t.model_id=d.model_id AND t.dimension_key=d.dimension_key AND t.lang=? WHERE d.model_id=? ORDER BY d.sort_order',(self.language,self.active.ident)).fetchall(); c.close()
            return ' | '.join(f'{label}: {value} {unit}' for label,value,unit in rows) if rows else ('No recorded dimensions are available.' if self.language=='en' else '\u0644\u0627 \u062a\u0648\u062c\u062f \u0623\u0628\u0639\u0627\u062f \u0645\u0633\u062c\u0644\u0629.')
        except Exception:
            return 'No recorded dimensions are available.' if self.language=='en' else '\u0644\u0627 \u062a\u0648\u062c\u062f \u0623\u0628\u0639\u0627\u062f \u0645\u0633\u062c\u0644\u0629.'
    def _build_tools(self, number):
        tools_en=[
            'Approved drawing set, calculator, safety glasses and marking pen.',
            'Tape measure, combination square, marker, deburring tool, clamps and PPE.',
            'Flat assembly jig, tape measure, framing square, clamps and approved joining equipment.',
            'Tape measure, level, squares, clamps, temporary supports and approved joining equipment.',
            'Clamps, square, drill/driver or approved joining equipment, and inspection light.',
            'Tape measure, drill/driver, torque tool for specified fasteners, level and PPE.',
            'Straightedge, level, square, inspection light and the approved inspection checklist.',
            'Surface-prep supplies, coating system, torque tool and the approved final checklist.'
        ]
        tools_ar=[
            '\u0645\u062e\u0637\u0637\u0627\u062a \u0645\u0639\u062a\u0645\u062f\u0629\u060c \u0622\u0644\u0629 \u062d\u0633\u0627\u0628\u060c \u0646\u0638\u0627\u0631\u0627\u062a \u0648\u0642\u0644\u0645 \u0639\u0644\u0627\u0645.',
            '\u0634\u0631\u064a\u0637 \u0642\u064a\u0627\u0633\u060c \u0645\u0633\u0637\u0631\u0629 \u0632\u0627\u0648\u064a\u0629\u060c \u0623\u062f\u0627\u0629 \u0625\u0632\u0627\u0644\u0629 \u0627\u0644\u062d\u0648\u0627\u0641 \u0648\u0645\u0639\u062f\u0627\u062a \u0627\u0644\u062d\u0645\u0627\u064a\u0629.',
            '\u0645\u0646\u0636\u062f\u0629 \u062a\u062c\u0645\u064a\u0639 \u0645\u0633\u062a\u0648\u064a\u0629\u060c \u0634\u0631\u064a\u0637 \u0642\u064a\u0627\u0633\u060c \u0645\u0633\u0637\u0631\u0629 \u0632\u0627\u0648\u064a\u0629\u060c \u0645\u0634\u0627\u0628\u0643 \u0648\u0645\u0639\u062f\u0627\u062a \u0648\u0635\u0644 \u0645\u0639\u062a\u0645\u062f\u0629.',
            '\u0634\u0631\u064a\u0637 \u0642\u064a\u0627\u0633\u060c \u0645\u064a\u0632\u0627\u0646\u060c \u0645\u0633\u0627\u0637\u0631 \u0648\u0645\u0634\u0627\u0628\u0643 \u0648\u062f\u0639\u0627\u0645\u0627\u062a \u0645\u0624\u0642\u062a\u0629.',
            '\u0645\u0634\u0627\u0628\u0643\u060c \u0645\u0633\u0637\u0631\u0629 \u0632\u0627\u0648\u064a\u0629\u060c \u0645\u062b\u0642\u0627\u0628/\u0645\u0641\u0643 \u0623\u0648 \u0645\u0639\u062f\u0627\u062a \u0648\u0635\u0644 \u0645\u0639\u062a\u0645\u062f\u0629.',
            '\u0634\u0631\u064a\u0637 \u0642\u064a\u0627\u0633\u060c \u0645\u062b\u0642\u0627\u0628/\u0645\u0641\u0643\u060c \u0623\u062f\u0627\u0629 \u0639\u0632\u0645\u060c \u0645\u064a\u0632\u0627\u0646 \u0648\u0645\u0639\u062f\u0627\u062a \u062d\u0645\u0627\u064a\u0629.',
            '\u0645\u0633\u0637\u0631\u0629 \u0645\u0633\u062a\u0642\u064a\u0645\u0629\u060c \u0645\u064a\u0632\u0627\u0646\u060c \u0645\u0633\u0637\u0631\u0629 \u0632\u0627\u0648\u064a\u0629\u060c \u0636\u0648\u0621 \u0641\u062d\u0635 \u0648\u0642\u0627\u0626\u0645\u0629 \u0627\u0644\u0641\u062d\u0635.',
            '\u0645\u0648\u0627\u062f \u062a\u062c\u0647\u064a\u0632 \u0627\u0644\u0633\u0637\u062d\u060c \u0646\u0638\u0627\u0645 \u0637\u0644\u0627\u0621\u060c \u0623\u062f\u0627\u0629 \u0639\u0632\u0645 \u0648\u0642\u0627\u0626\u0645\u0629 \u0627\u0644\u0641\u062d\u0635 \u0627\u0644\u0646\u0647\u0627\u0626\u064a\u0629.'
        ]
        return (tools_ar if self.language=='ar' else tools_en)[number-1]
    def _build_stage_image(self, number):
        """Use the user-supplied progressive 3D reference without stretching it."""
        reference=QPixmap(str(self.root/'assets'/'bunk-build-stages.png'))
        if not reference.isNull() and number<=4:
            panel_width=reference.width()//4
            return reference.copy((number-1)*panel_width,0,panel_width,reference.height())
        return self.view.pixmap() if self.view.pixmap() else QPixmap()
    def _structure_view_image(self, view_name, width=1020, height=540):
        """Render a fitted, dimensioned fixed view without changing the live camera."""
        if self.body is None:
            return QPixmap()
        axes={'front':(0,2,'X','Z'),'side':(1,2,'Y','Z'),'top':(0,1,'X','Y')}[view_name]
        bounds=self._structure_visual_bounds()
        for scene_body in self.scene_bodies:
            try: bounds.append(pb.getAABB(scene_body,-1,physicsClientId=self.client))
            except Exception: pass
        bounds=[box for box in bounds if all(math.isfinite(float(value)) for point in box for value in point)]
        if bounds:
            mins=[min(box[0][i] for box in bounds) for i in range(3)]
            maxs=[max(box[1][i] for box in bounds) for i in range(3)]
        else:
            mins=list(self.target); maxs=list(self.target)
        extents=[max(0.0,maxs[i]-mins[i]) for i in range(3)]
        # Visual-only models may not have collision AABBs. Fall back to their
        # recorded overall dimensions, then to the largest component envelope.
        if max(extents)<0.05:
            recorded={}
            try:
                c=sqlite3.connect('file:'+self.active.db.resolve().as_posix()+'?mode=ro',uri=True)
                rows=c.execute('SELECT dimension_key,value_text FROM dimensions WHERE model_id=?',(self.active.ident,)).fetchall(); c.close()
                for key,value in rows:
                    try: recorded[key]=[float(part.strip()) for part in value.replace('×','x').split('x') if part.strip()]
                    except (TypeError,ValueError): continue
            except Exception: pass
            length=next((recorded[k][0] for k in ('overall_length','length') if k in recorded and recorded[k]),None)
            depth=next((recorded[k][0] for k in ('overall_depth','depth','width') if k in recorded and recorded[k]),None)
            height_value=next((recorded[k][0] for k in ('overall_height','height','height_target') if k in recorded and recorded[k]),None)
            frame=recorded.get('component_frame',[])
            if frame:
                length=length or frame[0]
                if len(frame)>1: depth=depth or frame[1]
                if len(frame)>2: height_value=height_value or frame[2]
            for axis,value in enumerate((length,depth,height_value)):
                if value is not None: extents[axis]=max(0.01,value/100)
            center=list(self.target)
            mins=[center[i]-extents[i]/2 for i in range(3)]
            maxs=[center[i]+extents[i]/2 for i in range(3)]
        else:
            center=[(mins[i]+maxs[i])/2 for i in range(3)]
        horizontal_axis,vertical_axis=axes[0],axes[1]
        aspect=width/height
        half_height=max(extents[vertical_axis]/2,extents[horizontal_axis]/(2*aspect),0.25)*1.18
        fov=35.0
        distance=max(4.0,half_height/math.tan(math.radians(fov/2))*1.2+extents[3-horizontal_axis-vertical_axis]/2)
        direction,up={'front':((0,-1,0),(0,0,1)),'side':((1,0,0),(0,0,1)),'top':((0,-1,0),(0,0,1))}[view_name]
        eye=[center[i]+direction[i]*distance for i in range(3)]
        view=pb.computeViewMatrix(eye,center,up)
        projection=pb.computeProjectionMatrixFOV(fov,aspect,0.05,distance+max(extents)+5.0)
        saved_poses=[]
        if view_name=='top':
            # TinyRenderer's vertical look-at becomes degenerate at the pole.
            # Rotate the complete assembly into the front camera temporarily;
            # this is a true top projection and every pose is restored at once.
            quarter_turn=pb.getQuaternionFromEuler((math.pi/2,0,0))
            for body_id in (self.body,*self.scene_bodies.keys()):
                pos,orn=pb.getBasePositionAndOrientation(body_id,physicsClientId=self.client); saved_poses.append((body_id,pos,orn))
                offset=[pos[i]-center[i] for i in range(3)]
                rotated_offset,_=pb.multiplyTransforms((0,0,0),quarter_turn,offset,(0,0,0,1))
                rotated_pos=[center[i]+rotated_offset[i] for i in range(3)]
                _,rotated_orn=pb.multiplyTransforms((0,0,0),quarter_turn,(0,0,0),orn)
                pb.resetBasePositionAndOrientation(body_id,rotated_pos,rotated_orn,physicsClientId=self.client)
        try:
            image=pb.getCameraImage(width,height,view,projection,renderer=pb.ER_TINY_RENDERER,
                flags=pb.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,lightDirection=[-1.0,-2.0,4.0],lightColor=[1.0,1.0,1.0],lightAmbientCoeff=0.25,lightDiffuseCoeff=0.85,lightSpecularCoeff=3.2,
                physicsClientId=self.client)
        finally:
            for body_id,pos,orn in saved_poses:
                pb.resetBasePositionAndOrientation(body_id,pos,orn,physicsClientId=self.client)
        pixels=np.asarray(image[2],dtype=np.uint8).reshape((height,width,4)).copy()
        segmentation=np.asarray(image[4],dtype=np.int32).reshape((height,width))
        body_ids=segmentation & ((1 << 24)-1)
        model_pixels=body_ids==self.body
        for scene_body in self.scene_bodies:
            model_pixels |= body_ids==scene_body
        # Keep these drawing views about the structure, not the decorative room.
        pixels[:,:,:3][~model_pixels]=np.array([250,250,248],dtype=np.uint8)
        drawing=QPixmap.fromImage(QImage(pixels.tobytes(),width,height,QImage.Format_RGBA8888).copy())
        ys,xs=np.where(model_pixels)
        if not len(xs):
            # Keep a useful, dimensioned view available even if a renderer
            # omits segmentation for a visual-only model.
            painter=QPainter(drawing); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor('#b12020'),2))
            font=painter.font(); font.setPixelSize(16); font.setBold(True); painter.setFont(font)
            painter.drawText(QRect(24,24,width-48,40),Qt.AlignmentFlag.AlignCenter,'No rendered geometry' if self.language=='en' else 'لا تظهر هندسة في هذا المسقط')
            painter.drawText(QRect(24,height//2-25,width-48,32),Qt.AlignmentFlag.AlignCenter,f'{axes[2]} = {extents[axes[0]]*100:.1f} cm')
            painter.drawText(QRect(24,height//2+10,width-48,32),Qt.AlignmentFlag.AlignCenter,f'{axes[3]} = {extents[axes[1]]*100:.1f} cm')
            painter.end(); return drawing
        left,right,top,bottom=xs.min(),xs.max(),ys.min(),ys.max()
        painter=QPainter(drawing); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen=QPen(QColor('#b12020'),2); painter.setPen(pen)
        font=painter.font(); font.setPixelSize(13); font.setBold(True); painter.setFont(font)
        # Overall view-plane dimensions are drawn against the actual structure, not in a side table.
        horizontal_y=min(height-20,bottom+30); painter.drawLine(left,horizontal_y,right,horizontal_y)
        painter.drawLine(left,horizontal_y-7,left,horizontal_y+7); painter.drawLine(right,horizontal_y-7,right,horizontal_y+7)
        vertical_x=max(16,left-32); painter.drawLine(vertical_x,top,vertical_x,bottom)
        painter.drawLine(vertical_x-7,top,vertical_x+7,top); painter.drawLine(vertical_x-7,bottom,vertical_x+7,bottom)
        if max(extents)>0:
            overall=[value*100 for value in extents]
            painter.drawText((left+right)//2-48,horizontal_y+18,f'{axes[2]} = {overall[axes[0]]:.1f} cm')
            painter.save(); painter.translate(vertical_x-6,(top+bottom)//2+44); painter.rotate(-90)
            painter.drawText(0,0,f'{axes[3]} = {overall[axes[1]]:.1f} cm'); painter.restore()
        component_pen=QPen(QColor('#0b5f83'),1); painter.setPen(component_pen)
        small=painter.font(); small.setPixelSize(9); small.setBold(True); painter.setFont(small)
        # Put the component measurement directly on its rendered envelope.
        # A label is omitted when it cannot fit without covering another label.
        label_rects=[]
        for name,link in sorted(self.link_indices.items(),key=lambda item:item[1]):
            try:
                low,high=pb.getAABB(self.body,link,physicsClientId=self.client)
            except Exception:
                continue
            values=[(high[i]-low[i])*100 for i in range(3)]
            mask=(body_ids==self.body) & (((segmentation >> 24)-1)==link)
            link_ys,link_xs=np.where(mask)
            if not len(link_xs):
                continue
            x0,x1,y0,y1=link_xs.min(),link_xs.max(),link_ys.min(),link_ys.max()
            painter.drawRect(x0,y0,max(1,x1-x0),max(1,y1-y0))
            # Small or hidden details retain their outline but do not obscure the object with text.
            if name=='frame' or (x1-x0)<80 or (y1-y0)<18:
                continue
            label=f'{name.replace("_"," ").title()}  {values[axes[0]]:.1f} x {values[axes[1]]:.1f}'
            label_width=min(x1-x0-4,max(90,len(label)*5))
            label_x=max(x0+2,(x0+x1-label_width)//2)
            positions=(max(y0+13,(y0+y1)//2),y0+13,y1-2)
            for label_y in positions:
                rect=QRect(label_x,label_y-12,label_width,14)
                if any(rect.intersects(other) for other in label_rects):
                    continue
                painter.fillRect(rect,QColor(228,244,250,235))
                painter.drawText(rect,Qt.AlignmentFlag.AlignCenter,label)
                label_rects.append(rect)
                break
        painter.end(); return drawing
    def _structure_visual_bounds(self):
        """Return model bounds from visual meshes, including visual and link transforms."""
        if self.structure_bounds_cache is not None:
            return [self.structure_bounds_cache]
        points=[]
        try:
            for shape in pb.getVisualShapeData(self.body,physicsClientId=self.client) or ():
                link=int(shape[1]); geom=int(shape[2]); dims=shape[3]; filename=shape[4]
                if isinstance(filename,bytes): filename=filename.decode(errors='replace')
                local_pos=shape[5]; local_orn=shape[6]
                if link<0:
                    link_pos,link_orn=pb.getBasePositionAndOrientation(self.body,physicsClientId=self.client)
                else:
                    state=pb.getLinkState(self.body,link,computeForwardKinematics=True,physicsClientId=self.client)
                    link_pos,link_orn=state[4],state[5]
                origin_pos,origin_orn=pb.multiplyTransforms(link_pos,link_orn,local_pos,local_orn)
                if geom==pb.GEOM_MESH and filename:
                    mesh_path=Path(filename)
                    if mesh_path.exists() and mesh_path.suffix.lower()=='.obj':
                        scale=[float(v) for v in dims[:3]]
                        with mesh_path.open('r',encoding='utf-8',errors='replace') as source:
                            for line in source:
                                if line.startswith('v '):
                                    fields=line.split()
                                    vertex=[float(fields[i+1])*scale[i] for i in range(3)]
                                    world,_=pb.multiplyTransforms(origin_pos,origin_orn,vertex,(0,0,0,1))
                                    points.append(world)
                        continue
                # Use a conservative transformed sphere for primitive or
                # unsupported visual formats so they still contribute to fit.
                radius=max((abs(float(v)) for v in dims),default=0.05)
                if geom==pb.GEOM_BOX: radius*=math.sqrt(3)/2
                radius=max(0.01,radius)
                for dx in (-radius,radius):
                    for dy in (-radius,radius):
                        for dz in (-radius,radius):
                            world,_=pb.multiplyTransforms(origin_pos,origin_orn,(dx,dy,dz),(0,0,0,1))
                            points.append(world)
        except Exception:
            points=[]
        if points:
            self.structure_bounds_cache=(tuple(min(float(p[i]) for p in points) for i in range(3)),tuple(max(float(p[i]) for p in points) for i in range(3)))
            return [self.structure_bounds_cache]
        # Fall back to collision AABBs for formats we cannot inspect.
        bounds=[]
        for link in range(-1,pb.getNumJoints(self.body,physicsClientId=self.client)):
            try: bounds.append(pb.getAABB(self.body,link,physicsClientId=self.client))
            except Exception: pass
        return bounds
    def _structure_views_page(self):
        page=QWidget(); outer=QVBoxLayout(page); outer.setContentsMargins(4,2,4,2); outer.setSpacing(7)
        title=QLabel('Structure views and component dimensions' if self.language=='en' else '\u0645\u0633\u0627\u0642\u0637 \u0627\u0644\u0647\u064a\u0643\u0644 \u0648\u0623\u0628\u0639\u0627\u062f \u0627\u0644\u0645\u0643\u0648\u0646\u0627\u062a')
        title.setObjectName('materialName'); title.setAlignment(Qt.AlignmentFlag.AlignCenter); outer.addWidget(title)
        intro=QLabel('The red lines show the overall elevation dimensions. Each blue component envelope carries its own compact measurement label directly on the object.' if self.language=='en' else '\u062a\u0639\u0631\u0636 \u0627\u0644\u062e\u0637\u0648\u0637 \u0627\u0644\u062d\u0645\u0631\u0627\u0621 \u0623\u0628\u0639\u0627\u062f \u0627\u0644\u0645\u0646\u0638\u0631 \u0627\u0644\u0643\u0644\u064a\u0629. \u064a\u062d\u0645\u0644 \u0643\u0644 \u0625\u0637\u0627\u0631 \u0623\u0632\u0631\u0642 \u0642\u064a\u0627\u0633\u0647 \u0627\u0644\u0645\u062e\u062a\u0635\u0631 \u0645\u0628\u0627\u0634\u0631\u0629 \u0639\u0644\u0649 \u0627\u0644\u0645\u0643\u0648\u0646.')
        intro.setWordWrap(True); intro.setStyleSheet('color:#596b80;font-size:11px'); outer.addWidget(intro)
        tabs=QTabWidget(); labels={'front':'Front view','side':'Side view','top':'Top view'}
        if self.language=='ar': labels={'front':'\u0627\u0644\u0645\u0646\u0638\u0631 \u0627\u0644\u0623\u0645\u0627\u0645\u064a','side':'\u0627\u0644\u0645\u0646\u0638\u0631 \u0627\u0644\u062c\u0627\u0646\u0628\u064a','top':'\u0627\u0644\u0645\u0646\u0638\u0631 \u0627\u0644\u0639\u0644\u0648\u064a'}
        for view_name in ('front','side','top'):
            host=QWidget(); row=QVBoxLayout(host); row.setContentsMargins(4,4,4,4); row.setSpacing(8)
            image=QLabel(); image.setAlignment(Qt.AlignmentFlag.AlignCenter); image.setStyleSheet('background:#fafafa;border:1px solid #c6d3df;border-radius:5px;')
            pixmap=self._structure_view_image(view_name)
            if pixmap.isNull(): image.setText('Load a model to create this view.' if self.language=='en' else '\u062d\u0645\u0651\u0644 \u0646\u0645\u0648\u0630\u062c\u0627\u064b \u0644\u0625\u0646\u0634\u0627\u0621 \u0647\u0630\u0627 \u0627\u0644\u0645\u0646\u0638\u0631.')
            else: image.setPixmap(pixmap)
            row.addWidget(image,1); tabs.addTab(host,labels[view_name])
        outer.addWidget(tabs,1); return page
    def _make_build_dialog(self):
        words=BUILD_TEXT[self.language]
        dialog=QDialog(self); dialog.setWindowTitle(words['title']); dialog.resize(1080,760); dialog.setModal(False)
        layout=QVBoxLayout(dialog); layout.setContentsMargins(18,16,18,14); layout.setSpacing(10)
        heading=QLabel(words['title']); heading.setObjectName('materialsHeading'); heading.setAlignment(Qt.AlignmentFlag.AlignCenter); layout.addWidget(heading)
        self.build_pages=QStackedWidget(); self.build_pages.addWidget(self._structure_views_page()); per_page=2
        dimensions=self._build_measurements().split(' | ')[:3]
        # Only show the accurate frame-assembly stages; connection hardware has its own detailed guide.
        for start in range(0,min(4,len(words['steps'])),per_page):
            host=QWidget(); steps_layout=QHBoxLayout(host); steps_layout.setContentsMargins(2,3,6,3); steps_layout.setSpacing(12)
            for number,(heading_text,detail_text) in enumerate(words['steps'][start:start+per_page],start+1):
                card=QFrame(); card.setObjectName('materialCard'); card_layout=QVBoxLayout(card); card_layout.setContentsMargins(8,8,8,8); card_layout.setSpacing(5)
                stage_image=self._build_stage_image(number); card_layout.addWidget(BuildStepDiagram(number,stage_image),1)
                caption=QLabel(f'{number}. {heading_text}'); caption.setObjectName('materialName'); caption.setAlignment(Qt.AlignmentFlag.AlignCenter); caption.setWordWrap(True); card_layout.addWidget(caption)
                material='Perforated aluminum L-angle + gusset plates, bolts, washers and nylon-lock nuts' if number>=2 else 'Approved no-drill perforated-angle frame drawing'
                if self.language=='ar': material='\u0647\u064a\u0643\u0644 \u0623\u0644\u0645\u0646\u064a\u0648\u0645 \u0645\u0639 \u0645\u062b\u0628\u062a\u0627\u062a \u0645\u0642\u0627\u0648\u0645\u0629 \u0644\u0644\u0635\u062f\u0623' if number>=2 else '\u0645\u062e\u0637\u0637 \u0645\u0639\u062a\u0645\u062f \u0644\u0647\u064a\u0643\u0644 \u0627\u0644\u0623\u0644\u0645\u0646\u064a\u0648\u0645'
                specs=QLabel(('Materials: ' if self.language=='en' else '\u0627\u0644\u0645\u0648\u0627\u062f: ')+material+'\n'+('Tools: ' if self.language=='en' else '\u0627\u0644\u0623\u062f\u0648\u0627\u062a: ')+self._build_tools(number)); specs.setObjectName('materialSpec'); specs.setWordWrap(True); specs.setStyleSheet('color:#174d76;font-size:11px;'); card_layout.addWidget(specs)
                dim_label=QLabel(('Dimensions: ' if self.language=='en' else '\u0627\u0644\u0623\u0628\u0639\u0627\u062f: ')+ ' • '.join(dimensions)); dim_label.setObjectName('materialSpec'); dim_label.setWordWrap(True); dim_label.setStyleSheet('color:#7c4010;font-size:11px;font-weight:600;'); card_layout.addWidget(dim_label)
                steps_layout.addWidget(card,1)
            self.build_pages.addWidget(host)
        layout.addWidget(self.build_pages,1)
        nav=QHBoxLayout(); self.build_prev=QPushButton('\u2039'); self.build_next=QPushButton('\u203a'); self.build_prev.setToolTip('Previous build page'); self.build_next.setToolTip('Next build page'); self.build_page_label=QLabel(); self.build_page_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.build_prev.clicked.connect(lambda:self._set_build_page(self.build_pages.currentIndex()-1)); self.build_next.clicked.connect(lambda:self._set_build_page(self.build_pages.currentIndex()+1))
        nav.addWidget(self.build_prev); nav.addStretch(1); nav.addWidget(self.build_page_label); nav.addStretch(1); nav.addWidget(self.build_next); layout.addLayout(nav); self._set_build_page(0)
        connection=QPushButton('How the no-drill connection works' if self.language=='en' else '\u0643\u064a\u0641 \u062a\u0639\u0645\u0644 \u0627\u0644\u0648\u0635\u0644\u0629 \u0628\u062f\u0648\u0646 \u062b\u0642\u0628'); connection.clicked.connect(self._show_connection_detail); layout.addWidget(connection)
        note=QLabel('Visual sequence only — use an approved structural drawing before fabrication.' if self.language=='en' else '\u062a\u0633\u0644\u0633\u0644 \u0645\u0631\u0626\u064a \u0641\u0642\u0637 — \u0627\u0633\u062a\u062e\u062f\u0645 \u0645\u062e\u0637\u0637\u0627\u064b \u0625\u0646\u0634\u0627\u0626\u064a\u0627\u064b \u0645\u0639\u062a\u0645\u062f\u0627\u064b \u0642\u0628\u0644 \u0627\u0644\u062a\u0635\u0646\u064a\u0639.'); note.setAlignment(Qt.AlignmentFlag.AlignCenter); note.setStyleSheet('color:#596b80;font-size:11px'); layout.addWidget(note)
        dialog.setLayoutDirection(Qt.RightToLeft if self.language=='ar' else Qt.LeftToRight)
        return dialog
    def _set_build_page(self,index):
        if not hasattr(self,'build_pages'): return
        total=self.build_pages.count(); index=max(0,min(total-1,index)); self.build_pages.setCurrentIndex(index)
        self.build_prev.setEnabled(index>0); self.build_next.setEnabled(index<total-1)
        self.build_page_label.setText((f'Page {index+1} of {total}' if self.language=='en' else f'\u0627\u0644\u0635\u0641\u062d\u0629 {index+1} \u0645\u0646 {total}'))
    def _show_connection_detail(self):
        dialog=QDialog(self.build_dialog); dialog.setWindowTitle('No-drill connection details' if self.language=='en' else '\u062a\u0641\u0627\u0635\u064a\u0644 \u0627\u0644\u0648\u0635\u0644\u0629 \u0628\u062f\u0648\u0646 \u062b\u0642\u0628'); dialog.resize(1060,760)
        layout=QVBoxLayout(dialog); layout.setContentsMargins(18,16,18,16); layout.setSpacing(12)
        header=QHBoxLayout(); heading=QLabel('How the no-drill frame connection works' if self.language=='en' else '\u0643\u064a\u0641 \u062a\u0639\u0645\u0644 \u0648\u0635\u0644\u0629 \u0627\u0644\u0647\u064a\u0643\u0644 \u0628\u062f\u0648\u0646 \u062b\u0642\u0628'); heading.setObjectName('materialsHeading'); header.addWidget(heading,1)
        close_top=QPushButton('Close' if self.language=='en' else '\u0625\u063a\u0644\u0627\u0642'); close_top.clicked.connect(dialog.close); header.addWidget(close_top); layout.addLayout(header)
        connections=QLabel(); connections.setAlignment(Qt.AlignmentFlag.AlignCenter); connections.setStyleSheet('background:#f4f8fc;border:1px solid #0b3970;border-radius:8px;')
        connection_image=QPixmap(str(self.root/'assets'/'aluminum-frame-connections-consistent.png'))
        if not connection_image.isNull(): connections.setPixmap(connection_image.scaled(980,430,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
        layout.addWidget(connections)
        sizing=QLabel('No-drill connection shown: factory-perforated aluminum L-angle + external corner/gusset/ladder bracket + stainless bolt + washer + nylon-lock nut. Every fastener goes through existing factory holes; do not drill the bars. Angle section, hole pattern, plate thickness, bolt size/count and torque must be specified by the approved structural drawing.' if self.language=='en' else '\u0648\u0635\u0644\u0629 \u0628\u062f\u0648\u0646 \u062b\u0642\u0628: \u0632\u0627\u0648\u064a\u0629 \u0623\u0644\u0645\u0646\u064a\u0648\u0645 \u0645\u062b\u0642\u0628\u0629 \u0645\u0635\u0646\u0639\u064a\u0627\u064b + \u062d\u0627\u0645\u0644 \u062e\u0627\u0631\u062c\u064a + \u0628\u0631\u063a\u064a \u0635\u0644\u0628 \u0648\u0648\u0627\u0634\u0631 \u0648\u0635\u0627\u0645\u0648\u0644\u0629 \u0642\u0641\u0644. \u0643\u0644 \u0627\u0644\u0645\u062b\u0628\u062a\u0627\u062a \u062a\u0645\u0631 \u0639\u0628\u0631 \u062b\u0642\u0648\u0628 \u0627\u0644\u0645\u0635\u0646\u0639\u061b \u0644\u0627 \u062a\u062b\u0642\u0628 \u0627\u0644\u0632\u0648\u0627\u064a\u0627. \u064a\u062d\u062f\u062f \u0627\u0644\u0645\u062e\u0637\u0637 \u0627\u0644\u0647\u0646\u062f\u0633\u064a \u0642\u0637\u0627\u0639 \u0627\u0644\u0632\u0627\u0648\u064a\u0629 \u0648\u0646\u0645\u0637 \u0627\u0644\u062b\u0642\u0648\u0628 \u0648\u0633\u0645\u0643 \u0627\u0644\u0635\u0641\u064a\u062d\u0629 \u0648\u062d\u062c\u0645 \u0648\u0639\u062f\u062f \u0627\u0644\u0628\u0631\u0627\u063a\u064a \u0648\u0627\u0644\u0639\u0632\u0645.'); sizing.setObjectName('materialSpec'); sizing.setWordWrap(True); sizing.setStyleSheet('background:#fff3d6;color:#563d12;border:1px solid #e8c878;border-radius:6px;padding:8px;font-size:12px;'); layout.addWidget(sizing)
        sequence=QLabel('1. Align the factory holes in both L-angle bars.  2. Place the corner/gusset bracket on the outside.  3. Pass each stainless bolt through the existing holes.  4. Add washer and nylon-lock nut.  5. Tighten only to the torque in the approved drawing; repeat at every specified bracket.' if self.language=='en' else '\u0627\u062d\u0630 \u0645\u062d\u0627\u0630\u0627\u0629 \u062b\u0642\u0648\u0628 \u0627\u0644\u0645\u0635\u0646\u0639 \u0641\u064a \u0627\u0644\u0632\u0627\u0648\u064a\u062a\u064a\u0646\u060c \u0636\u0639 \u0627\u0644\u062d\u0627\u0645\u0644 \u0627\u0644\u062e\u0627\u0631\u062c\u064a\u060c \u0645\u0631\u0631 \u0627\u0644\u0628\u0631\u063a\u064a\u060c \u0623\u0636\u0641 \u0627\u0644\u0648\u0627\u0634\u0631 \u0648\u0635\u0627\u0645\u0648\u0644\u0629 \u0627\u0644\u0642\u0641\u0644\u060c \u062b\u0645 \u0634\u062f \u0628\u0639\u0632\u0645 \u0627\u0644\u0645\u062e\u0637\u0637 \u0627\u0644\u0645\u0639\u062a\u0645\u062f.'); sequence.setObjectName('materialSpec'); sequence.setWordWrap(True); sequence.setStyleSheet('font-size:13px;color:#174d76;font-weight:600;'); layout.addWidget(sequence)
        close=QPushButton('Close connection details' if self.language=='en' else '\u0625\u063a\u0644\u0627\u0642 \u062a\u0641\u0627\u0635\u064a\u0644 \u0627\u0644\u0648\u0635\u0644\u0629'); close.clicked.connect(dialog.close); layout.addWidget(close)
        dialog.exec()
    def _show_build_dialog(self):
        old=self.build_dialog; self.build_dialog=self._make_build_dialog(); old.close(); old.deleteLater()
        self.build_dialog.show(); self.build_dialog.raise_(); self.build_dialog.activateWindow()
    def _menus(self):
        self.menuBar().clear(); lm=self.menuBar().addMenu(self.t('language'))
        for lang,key in [('en','english'),('ar','arabic')]:
            a=QAction(self.t(key),self,checkable=True,checked=self.language==lang); a.setToolTip(f'Switch the interface to {self.t(key)}'); a.triggered.connect(lambda checked=False,x=lang:self.set_language(x)); lm.addAction(a)
        pm=self.menuBar().addMenu(self.t('print')); self.print_views={}
        for key in ['front','back','left','right','top','bottom','3d','current','all']:
            a=QAction(self.t(key),self,checkable=True); a.setToolTip(f'Include the {self.t(key).lower()} view in the printout'); a.setChecked(key in ['front','left','right','top']); pm.addAction(a); self.print_views[key]=a
        self.closed_action=QAction(self.t('closed'),self,checkable=True,checked=True); self.closed_action.setToolTip('Print the model with drawers and moving parts closed'); pm.addAction(self.closed_action)
        for key in ['preview','print_action','pdf','png']:
            a=QAction(self.t(key),self); a.setToolTip({'preview':'Preview the selected model views','print_action':'Print the selected model views','pdf':'Export the selected views as a PDF','png':'Save the selected views as images'}[key]); pm.addAction(a)
            if key=='preview': a.triggered.connect(self.preview)
            elif key=='print_action': a.triggered.connect(self.print_dialog)
            elif key=='pdf': a.triggered.connect(lambda:self.export('pdf'))
            else: a.triggered.connect(lambda:self.export('png'))
        self.language_btn.setText(''); self.language_btn.setIcon(self._toolbar_icon('language')); self.language_btn.setMenu(lm)
        self.print_btn.setText(''); self.print_btn.setIcon(self._toolbar_icon('print')); self.print_btn.setMenu(pm)
        self.material_btn.setText(''); self.material_btn.setIcon(self._toolbar_icon('material'))
        self.build_btn.setText(''); self.build_btn.setIcon(self._toolbar_icon('build'))
        self._relabel()
    def _relabel(self):
        if hasattr(self,'view'): self.view.setToolTip(self._interaction_tooltip())
        self.library_dialog.setWindowTitle(self.t('library')); self.add_btn.setText(self.t('add')); self.scan_btn.setText(self.t('scan')); self.dim_group.setTitle(self.t('dimensions')); self.move_group.setTitle(self.t('movement')); self.controls_dialog.setWindowTitle(self.t('movement')); self.dim_dialog.setWindowTitle(self.t('dimensions')); self.view_dim_title.setText(self.t('dimensions')); self.status_label.setText(self.t('warning'))
        self.material_btn.setToolTip(MATERIAL_TEXT[self.language]['title'])
        self.build_btn.setToolTip(BUILD_TEXT[self.language]['title'])
        was_build_open=self.build_dialog.isVisible()
        old_build_dialog=self.build_dialog
        self.build_dialog=self._make_build_dialog()
        old_build_dialog.close(); old_build_dialog.deleteLater()
        if was_build_open: self.build_dialog.show()
        was_showing_materials=self.viewer_stack.currentWidget() is self.materials_page
        old_page=self.materials_page
        self.materials_page=self._make_materials_page()
        self.viewer_stack.removeWidget(old_page); old_page.deleteLater(); self.viewer_stack.insertWidget(1,self.materials_page)
        self.viewer_stack.setCurrentWidget(self.materials_page if was_showing_materials else self.view)
        self.material_btn.setChecked(was_showing_materials)
        self._populate_model_menu()
    def scan(self):
        seen={(str(x.db.resolve()),x.ident) for x in self.rows}
        for root in self.roots:
            paths=[root] if root.is_file() else list(root.rglob('*')) if root.exists() else []
            for p in paths:
                if p.suffix.lower() not in ('.db','.sqlite','.sqlite3'): continue
                try:
                    uri='file:'+p.resolve().as_posix()+'?mode=ro'; c=sqlite3.connect(uri,uri=True)
                    for ident,name,urdf,thumbnail in c.execute('SELECT id,name,urdf_path,thumbnail_path FROM models'):
                        key=(str(p.resolve()),ident)
                        if key not in seen:
                            thumb=(p.parent/thumbnail).resolve() if thumbnail else None
                            self.rows.append(ModelRow(p,ident,name,(p.parent/urdf).resolve(),thumb)); seen.add(key)
                    c.close()
                except Exception as e: self.status_label.setText(f'{p.name}: {e}')
        self._populate_categories()
        self._populate_library()
        self._populate_model_menu()
        if self.visible_rows and self.active is None: self.lib.setCurrentRow(0)
    def _category_for_row(self,row):
        for root in self.roots:
            if not root.is_dir(): continue
            try:
                relative=row.db.resolve().relative_to(root.resolve())
                return relative.parts[0] if len(relative.parts)>1 else 'Other'
            except ValueError: pass
        return 'Other'
    def _populate_categories(self):
        if not hasattr(self,'category_combo'): return
        current=self.category_combo.currentData() or 'all'
        categories=sorted({self._category_for_row(row) for row in self.rows},key=str.casefold)
        self.category_combo.blockSignals(True); self.category_combo.clear(); self.category_combo.addItem('All categories','all')
        for category in categories: self.category_combo.addItem(category.replace('_',' ').title(),category)
        index=self.category_combo.findData(current); self.category_combo.setCurrentIndex(index if index>=0 else 0); self.category_combo.blockSignals(False)
    def _category_changed(self,index):
        self._populate_library(); self._populate_model_menu()
        if self.visible_rows and self.active not in self.visible_rows: self.select_model(0)
    def _localized_name(self,row):
        """Use the package directory name consistently in cards, headers and output."""
        return row.db.parent.name
    def _populate_library(self):
        selected_category=self.category_combo.currentData() if hasattr(self,'category_combo') else 'all'
        self.visible_rows=[row for row in self.rows if selected_category in (None,'all') or self._category_for_row(row)==selected_category]
        selected=next((i for i,r in enumerate(self.visible_rows) if r==self.active),-1)
        self.lib.blockSignals(True); self.lib.clear()
        for r in self.visible_rows:
            item=QListWidgetItem(f'{self._localized_name(r)}\n{r.db.name}'); item.setToolTip(f'Load {self._localized_name(r)}'); self.lib.addItem(item)
        if selected>=0: self.lib.setCurrentRow(selected)
        self.lib.blockSignals(False)
    def _populate_model_menu(self):
        if not hasattr(self,'model_cards_layout'): return
        while self.model_cards_layout.count():
            item=self.model_cards_layout.takeAt(0); widget=item.widget()
            if widget: widget.deleteLater()
        self.model_cards=[]
        for index,row in enumerate(self.visible_rows):
            card=QToolButton(); card.setObjectName('modelCard'); card.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon); card.setIconSize(QSize(150,78)); card.setFixedSize(176,112); card.setText(self._localized_name(row)); card.setToolTip(self._localized_name(row)); card.setCheckable(True); card.setChecked(row==self.active)
            if row.thumbnail and row.thumbnail.is_file(): card.setIcon(QIcon(QPixmap(str(row.thumbnail))))
            card.clicked.connect(lambda checked=False,i=index:self._select_menu_model(i)); self.model_cards_layout.addWidget(card); self.model_cards.append(card)
        self.model_cards_layout.addStretch(1)
        self.model_cards_scroll.setVisible(bool(self.visible_rows))
    def _select_menu_model(self,index):
        if index<0 or index>=len(self.visible_rows): return
        self.select_model(index)
        self.lib.blockSignals(True)
        self.lib.setCurrentRow(index)
        self.lib.blockSignals(False)
        self._sync_model_menu()
    def _sync_model_menu(self):
        for i,card in enumerate(getattr(self,'model_cards',[])): card.setChecked(i<len(self.visible_rows) and self.visible_rows[i]==self.active)
    def add_databases(self):
        files,_=QFileDialog.getOpenFileNames(self,self.t('add'),str(self.root),'SQLite (*.db *.sqlite *.sqlite3)')
        if files: self.roots.extend(Path(x) for x in files); self.scan()
    def scan_folder(self):
        folder=QFileDialog.getExistingDirectory(self,self.t('scan'),str(self.root))
        if folder: self.roots.append(Path(folder)); self.scan()
    def select_model(self,index):
        if index<0 or index>=len(self.visible_rows): return
        self.active=self.visible_rows[index]
        self.model_title.setText(self._localized_name(self.active))
        self._sync_model_menu()
        self.timer.stop(); self.animations.clear(); pb.resetSimulation(physicsClientId=self.client); self.body=None; self.scene_bodies={}; self.room_bodies=[]; self.room_colors={}; self.structure_bounds_cache=None; self.selected_scene_body=None; self.rotation_target='bed'; self.selected_color_link=None; self.selected_wood_link=None; self.wood_shapes_by_link={}; self.wood_texture_ids={}; self.metal_shapes_by_link={}; self.color_changed=False; self.joints=[]; self.link_indices={}; self.pick_joint_by_link={}; self.controls=[]
        if not self.active.urdf.exists(): QMessageBox.warning(self,'Model unavailable',str(self.active.urdf)); return
        try:
            visual_urdf,wood_meshes,self.metal_shapes_by_link=self._prepare_visual_urdf()
            try:
                self.body=pb.loadURDF(str(visual_urdf),useFixedBase=True,flags=pb.URDF_USE_SELF_COLLISION,physicsClientId=self.client)
            finally:
                visual_urdf.unlink(missing_ok=True)
            for i in range(pb.getNumJoints(self.body,physicsClientId=self.client)):
                info=pb.getJointInfo(self.body,i,physicsClientId=self.client)
                self.link_indices[info[12].decode()]=i
                if info[2] in (pb.JOINT_PRISMATIC,pb.JOINT_REVOLUTE):
                    name=info[1].decode(); lo=float(info[8]); hi=float(info[9])
                    # Retain the model's full drawer/mattress travel. Limit the
                    # trundle to a supported deployment so it still overlaps
                    # the frame instead of looking detached at full extension.
                    if name=='trundle_joint': hi=min(hi,lo+1.20)
                    self.joints.append((i,name,lo,hi))
            self.wood_shapes_by_link=self._find_wood_visual_shapes(wood_meshes)
            self._apply_metal_finish()
            self._tint_white_mattresses()
            movable_by_link={i:(i,name,lo,hi) for i,name,lo,hi in self.joints}
            for link in range(pb.getNumJoints(self.body,physicsClientId=self.client)):
                ancestor=link
                while ancestor>=0:
                    if ancestor in movable_by_link:
                        self.pick_joint_by_link[link]=movable_by_link[ancestor]; break
                    ancestor=pb.getJointInfo(self.body,ancestor,physicsClientId=self.client)[16]
            for i,name,lo,hi in self.joints:
                home=self._joint_home(name,lo,hi)
                if home is not None: pb.resetJointState(self.body,i,home,physicsClientId=self.client)
            self._load_scene_objects()
            self._fit_camera()
            self._load_room_environment()
            self._joint_widgets(); self._dimension_widgets(); self.render()
        except Exception as e:
            print(f'Model load error: {e}',file=sys.stderr)
            QMessageBox.critical(self,'Load error',str(e))
    def _load_scene_objects(self):
        try:
            connection=sqlite3.connect('file:'+self.active.db.resolve().as_posix()+'?mode=ro',uri=True)
            rows=connection.execute('SELECT object_key,urdf_path,x,y,z,roll,pitch,yaw FROM scene_objects WHERE model_id=?',(self.active.ident,)).fetchall(); connection.close()
        except Exception: return
        for key,path,x,y,z,roll,pitch,yaw in rows:
            asset=(self.active.db.parent/path).resolve()
            if not asset.is_file(): continue
            orientation=pb.getQuaternionFromEuler((roll,pitch,yaw))
            scale=0.91315 if key=='portable_ladder' else 1.0
            # Scene objects are directly positioned by the viewer, so they must not be fixed-base bodies.
            body=pb.loadURDF(str(asset),basePosition=(x,y,z),baseOrientation=orientation,useFixedBase=False,globalScaling=scale,physicsClientId=self.client)
            self.scene_bodies[body]=key
    def _load_room_environment(self):
        # Force display colors after TinyRenderer lighting. Its room-scale
        # specular highlights otherwise wash light furniture surfaces to white.
        def add_room_body(shape,position,rgb,orientation=(0,0,0,1)):
            body=pb.createMultiBody(baseMass=0,baseVisualShapeIndex=shape,basePosition=position,
                baseOrientation=orientation,physicsClientId=self.client)
            self.room_bodies.append(body); self.room_colors[body]=tuple(rgb)
        matte=[0,0,0]
        surfaces=(([5.0,5.0,0.05],[0,0,-0.06],[0.22,0.22,0.21,1],[58,55,50]),
                  ([5.0,0.05,1.35],[0,3.3,1.35],[0.72,0.73,0.68,1],[202,195,177]),
                  ([0.05,5.0,1.35],[-3.4,0,1.35],[0.62,0.68,0.64,1],[151,169,155]),
                  ([5.0,5.0,0.05],[0,0,2.75],[0.57,0.63,0.65,1],[151,169,174]))
        for half_extents,position,color,rgb in surfaces:
            visual=pb.createVisualShape(pb.GEOM_BOX,halfExtents=half_extents,rgbaColor=color,specularColor=matte,physicsClientId=self.client)
            add_room_body(visual,position,rgb)
        # Large-format warm-stone tiles with narrow dark grout.
        tile_rgba=([0.48,0.45,0.39,1],[0.53,0.50,0.44,1])
        tile_rgb=([143,134,116],[158,149,131])
        tile_shapes=[pb.createVisualShape(pb.GEOM_BOX,halfExtents=[0.485,0.485,0.003],rgbaColor=color,specularColor=matte,physicsClientId=self.client)
                     for color in tile_rgba]
        for row in range(10):
            for col in range(10):
                x=-4.5+col; y=-4.5+row
                color_index=(row+col)%2
                add_room_body(tile_shapes[color_index],[x,y,-0.007],tile_rgb[color_index])
        picture_frame=pb.createVisualShape(pb.GEOM_BOX,halfExtents=[0.78,0.03,0.54],rgbaColor=[0.20,0.13,0.08,1],specularColor=matte,physicsClientId=self.client)
        picture_mat=pb.createVisualShape(pb.GEOM_BOX,halfExtents=[0.72,0.022,0.48],rgbaColor=[0.83,0.77,0.65,1],specularColor=matte,physicsClientId=self.client)
        picture=pb.createVisualShape(pb.GEOM_BOX,halfExtents=[0.68,0.015,0.44],rgbaColor=[0.30,0.49,0.60,1],specularColor=matte,physicsClientId=self.client)
        picture_hill=pb.createVisualShape(pb.GEOM_BOX,halfExtents=[0.68,0.012,0.14],rgbaColor=[0.38,0.38,0.28,1],specularColor=matte,physicsClientId=self.client)
        picture_ridge=pb.createVisualShape(pb.GEOM_BOX,halfExtents=[0.68,0.010,0.07],rgbaColor=[0.64,0.36,0.24,1],specularColor=matte,physicsClientId=self.client)
        picture_sun=pb.createVisualShape(pb.GEOM_SPHERE,radius=0.09,rgbaColor=[0.95,0.65,0.29,1],specularColor=matte,physicsClientId=self.client)
        light=pb.createVisualShape(pb.GEOM_SPHERE,radius=0.22,rgbaColor=[1.0,0.88,0.54,1],physicsClientId=self.client)
        side_orientation=pb.getQuaternionFromEuler((0,0,math.pi/2))
        add_room_body(picture_frame,[-3.24,-0.55,1.88],[60,39,23],side_orientation)
        add_room_body(picture_mat,[-3.20,-0.55,1.88],[211,197,166],side_orientation)
        add_room_body(picture,[-3.16,-0.55,1.88],[83,132,158],side_orientation)
        add_room_body(picture_hill,[-3.13,-0.55,1.73],[104,104,76],side_orientation)
        add_room_body(picture_ridge,[-3.11,-0.55,1.91],[168,97,63],side_orientation)
        add_room_body(picture_sun,[-3.11,-0.27,2.09],[244,166,74])
        self.room_bodies.append(pb.createMultiBody(baseMass=0,baseVisualShapeIndex=light,basePosition=[1.8,0,2.55],physicsClientId=self.client))
    def _joint_widgets(self):
        while self.move_layout.count():
            item=self.move_layout.takeAt(0); w=item.widget(); w and w.deleteLater()
        self.controls=[]; self.control_value_labels={}
        for idx,name,lo,hi in self.joints:
            label,minimum,maximum=self._joint_text(name)
            row=QFrame(); row.setObjectName('jointRow'); form=QVBoxLayout(row); form.setContentsMargins(7,5,7,5); form.setSpacing(3)
            heading=QHBoxLayout(); title=QLabel(label); title.setObjectName('jointTitle'); heading.addWidget(title,1)
            current=pb.getJointState(self.body,idx,physicsClientId=self.client)[0]; val=QLabel(f'{current:.2f} m'); self.control_value_labels[idx]=val; heading.addWidget(val); form.addLayout(heading)
            slider=QSlider(Qt.Horizontal); slider.setRange(0,1000); slider.setValue(0)
            if hi>lo:
                slider.blockSignals(True); slider.setValue(round((current-lo)/(hi-lo)*1000)); slider.blockSignals(False)
            slider.setToolTip(f'Adjust {label.lower()} position')
            slider.valueChanged.connect(lambda n,i=idx,a=lo,b=hi,v=val:self._joint_changed(i,a+(b-a)*n/1000,v))
            buttons=QHBoxLayout(); close=QPushButton(minimum); op=QPushButton(maximum); close.setToolTip(f'Move {label.lower()} to {minimum.lower()}'); op.setToolTip(f'Move {label.lower()} to {maximum.lower()}'); buttons.addWidget(close); buttons.addWidget(op)
            close.clicked.connect(lambda checked=False,i=idx,v=lo:self._animate_joint_to(i,v))
            op.clicked.connect(lambda checked=False,i=idx,v=hi:self._animate_joint_to(i,v))
            form.addWidget(slider); form.addLayout(buttons); self.move_layout.addWidget(row); self.controls.append((idx,slider))
        reset=QPushButton(self.t('reset')); reset.setToolTip('Close moving parts and restore the default camera'); reset.clicked.connect(self.reset_model); self.move_layout.addWidget(reset)
    def _joint_text(self,name):
        try:
            c=sqlite3.connect('file:'+self.active.db.resolve().as_posix()+'?mode=ro',uri=True)
            row=c.execute('SELECT label,min_label,max_label FROM joint_text WHERE model_id=? AND joint_name=? AND lang=?',(self.active.ident,name,self.language)).fetchone(); c.close()
            if row:return row
        except Exception: pass
        return name,self.t('close'),self.t('open')
    def _joint_home(self,name,lo,hi):
        try:
            c=sqlite3.connect('file:'+self.active.db.resolve().as_posix()+'?mode=ro',uri=True)
            row=c.execute('SELECT home FROM joint_actions WHERE joint_name=?',(name,)).fetchone(); c.close()
            if row and row[0] is not None: return max(lo,min(hi,float(row[0])))
        except Exception: pass
        return None
    def _dimension_widgets(self):
        layouts=(self.dims,self.view_dims_layout)
        for layout in layouts:
            while layout.count():
                item=layout.takeAt(0); w=item.widget()
                if w: w.deleteLater()
        try:
            c=sqlite3.connect('file:'+self.active.db.resolve().as_posix()+'?mode=ro',uri=True)
            rows=c.execute('SELECT d.dimension_key,d.value_text,d.unit,COALESCE(t.label,d.dimension_key),d.status FROM dimensions d LEFT JOIN dimension_text t ON t.model_id=d.model_id AND t.dimension_key=d.dimension_key AND t.lang=? WHERE d.model_id=? ORDER BY d.sort_order',(self.language,self.active.ident)).fetchall(); c.close()
            for key,value,unit,label,status in rows:
                status_labels_en={'target':'Target','provisional':'Provisional mesh measurement','verified':'Geometry checked'}
                status_labels_ar={'target':'مستهدف','provisional':'قياس تقريبي من الشبكة','verified':'تم التحقق من الهندسة'}
                status_label=(status_labels_ar if self.language=='ar' else status_labels_en).get(status,status)
                for index,layout in enumerate(layouts):
                    w=QLabel(f'<b>{label}</b><br>{value} {unit}<br><small>{status_label}</small>')
                    w.setWordWrap(True)
                    if index: w.setObjectName('dimensionValue')
                    layout.addWidget(w)
        except Exception:
            for layout in layouts: layout.addWidget(QLabel(self.t('missing')))
        for index,layout in enumerate(layouts):
            warn=QLabel(self.t('warning')); warn.setWordWrap(True)
            warn.setStyleSheet('color:#ffbd72;font-weight:bold' if index else 'color:#9b241b;font-weight:bold')
            layout.addWidget(warn)
    def _joint_changed(self,i,val,label):
        self.animations.pop(i,None)
        pb.resetJointState(self.body,i,val,physicsClientId=self.client); self.structure_bounds_cache=None; label.setText(f'{val:.2f} m'); self.render()
    def _animate_joint_to(self,index,target):
        if self.body is None: return
        joint=next((item for item in self.joints if item[0]==index),None)
        if joint is None: return
        _,_,lower,upper=joint
        target=max(lower,min(upper,float(target)))
        current=float(pb.getJointState(self.body,index,physicsClientId=self.client)[0])
        if abs(target-current)<1e-4:
            self.animations.pop(index,None); return
        span=max(upper-lower,1e-6)
        travel_fraction=min(1.0,abs(target-current)/span)
        duration=self.animation_seconds*(0.45+0.55*math.sqrt(travel_fraction))
        self.animations[index]=(current,target,time.monotonic(),duration)
        self.timer.start(16)
    def _toggle_axis_rotation(self, axis, checked):
        if checked:
            for other,button in self.axis_rotation_buttons.items():
                if other!=axis: button.setChecked(False)
            self.axis_handle.hide()
            # The last clicked object decides whether the bed or ladder is rotated.
            self.auto_rotation_body=self.selected_scene_body if self.rotation_target=='scene' and self.selected_scene_body in self.scene_bodies else None
            self.auto_rotation_axis=axis; self._rotation_last_tick=time.monotonic()
            if self.auto_rotation_body is not None:
                self._rotate_scene_body(self.auto_rotation_body,axis.lower(),8)
            else:
                self._rotate_model_body(axis.lower(),8)
            self.rotation_timer.setInterval(100); self.rotation_timer.start()
            self.statusBar().showMessage(f'Automatic rotation around {axis} is on. Click the same axis to stop.')
        elif self.auto_rotation_axis==axis:
            self.auto_rotation_axis=None; self.auto_rotation_body=None
            self.rotation_timer.stop(); self.rotation_timer.setInterval(16); self.render()
            self.axis_handle.hide()
    def _auto_rotate(self):
        axis=self.auto_rotation_axis
        if axis not in self.axis_rotation_buttons or not self.axis_rotation_buttons[axis].isChecked():
            self.auto_rotation_axis=None; self.auto_rotation_body=None; self.rotation_timer.stop(); return
        now=time.monotonic()
        elapsed=max(0.0,min(0.15,now-self._rotation_last_tick))
        self._rotation_last_tick=now
        step=24.0*elapsed
        if self.auto_rotation_body in self.scene_bodies:
            self._rotate_scene_body(self.auto_rotation_body,axis.lower(),step)
        else:
            self._rotate_model_body(axis.lower(),step)
    def _rotate_model_body(self, axis, degrees):
        """Rotate the loaded furniture about its own base; the room stays fixed."""
        if self.body is None:
            return
        position,orientation=pb.getBasePositionAndOrientation(self.body,physicsClientId=self.client)
        radians=math.radians(degrees)
        euler={'x':(radians,0,0),'y':(0,radians,0),'z':(0,0,radians)}[axis]
        delta=pb.getQuaternionFromEuler(euler)
        updated=pb.multiplyTransforms((0,0,0),delta,(0,0,0),orientation)[1]
        pb.resetBasePositionAndOrientation(self.body,position,updated,physicsClientId=self.client)
        self.render()
    def _toolbar_icon(self, kind):
        pixmap=QPixmap(28,28); pixmap.fill(Qt.GlobalColor.transparent)
        painter=QPainter(pixmap); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen=QPen(Qt.GlobalColor.white,1.7); pen.setCapStyle(Qt.PenCapStyle.RoundCap); painter.setPen(pen)
        if kind in ('axis_x','axis_y','axis_z','orbit','reset'):
            painter.drawArc(4,4,20,20,150*16,300*16)
            painter.drawLine(17,2,22,5); painter.drawLine(17,2,18,8)
            if kind.startswith('axis_'):
                axis=kind[-1].upper(); font=painter.font(); font.setPixelSize(13); font.setBold(True); painter.setFont(font)
                painter.drawText(pixmap.rect(),Qt.AlignmentFlag.AlignCenter,axis)
        elif kind=='color':
            painter.setBrush(QColor('#ffd429')); painter.drawEllipse(5,5,18,18); painter.setBrush(QColor('#075eef')); painter.drawEllipse(12,3,9,9); painter.setBrush(QColor('#cf3a62')); painter.drawEllipse(17,13,8,8)
        elif kind in ('zoom_in','zoom_out'):
            painter.drawEllipse(2,2,16,16); painter.drawLine(16,16,24,24)
            painter.drawLine(6,10,14,10)
            if kind=='zoom_in': painter.drawLine(10,6,10,14)
        elif kind=='pan':
            painter.drawLine(14,3,14,25); painter.drawLine(3,14,25,14)
            painter.drawLine(14,3,11,7); painter.drawLine(14,3,17,7)
            painter.drawLine(14,25,11,21); painter.drawLine(14,25,17,21)
            painter.drawLine(3,14,7,11); painter.drawLine(3,14,7,17)
            painter.drawLine(25,14,21,11); painter.drawLine(25,14,21,17)
        elif kind in ('front','side','top'):
            painter.drawRect(4,4,20,20)
            if kind=='front': painter.drawLine(6,10,22,10)
            elif kind=='side': painter.drawLine(14,5,14,23)
            else: painter.drawRect(9,9,10,10)
        elif kind=='library':
            painter.drawRoundedRect(4,5,18,5,1,1); painter.drawRoundedRect(4,12,18,5,1,1); painter.drawRoundedRect(4,19,18,5,1,1)
        elif kind=='move':
            for y,x in ((6,10),(14,18),(22,7)):
                painter.drawLine(4,y,24,y); painter.drawEllipse(x-2,y-2,4,4)
        elif kind=='info':
            painter.drawEllipse(3,3,22,22); font=painter.font(); font.setPixelSize(18); font.setBold(True); painter.setFont(font); painter.drawText(pixmap.rect(),Qt.AlignmentFlag.AlignCenter,'i')
        elif kind=='material':
            painter.drawRect(6,7,16,16); painter.drawLine(6,7,13,3); painter.drawLine(22,7,15,3); painter.drawLine(13,3,15,3); painter.drawLine(14,7,14,23)
        elif kind=='build':
            painter.drawLine(6,22,22,6); painter.drawEllipse(3,18,7,7); painter.drawRect(17,3,7,7)
        elif kind=='language':
            painter.drawEllipse(3,3,22,22); painter.drawLine(3,14,25,14); painter.drawLine(14,3,14,25); painter.drawArc(7,3,14,22,90*16,180*16); painter.drawArc(7,3,14,22,270*16,180*16)
        elif kind=='print':
            painter.drawRect(6,3,16,8); painter.drawRect(4,10,20,11); painter.drawRect(8,17,12,8); painter.drawLine(19,13,21,13)
        elif kind=='exit':
            painter.drawRect(4,4,14,20); painter.drawLine(13,14,25,14); painter.drawLine(21,10,25,14); painter.drawLine(21,18,25,14)
        painter.end(); return QIcon(pixmap)
    def pan_view(self,dx,dy):
        if self.selected_scene_body is not None: self.drag_scene_object(dx*80,-dy*80); return
        self.target[0]+=dx; self.target[2]+=dy; self.render()
    def _camera(self):
        return pb.computeViewMatrixFromYawPitchRoll(self.target,self.camera_dist,self.camera_yaw,self.camera_pitch,self.camera_roll,2)
    def _fit_camera(self):
        if self.body is None: return
        bounds=[]
        for link in range(-1,pb.getNumJoints(self.body,physicsClientId=self.client)):
            try: bounds.append(pb.getAABB(self.body,link,physicsClientId=self.client))
            except Exception: pass
        for body in self.scene_bodies:
            try: bounds.append(pb.getAABB(body,-1,physicsClientId=self.client))
            except Exception: pass
        if not bounds: return
        mins=[min(box[0][axis] for box in bounds) for axis in range(3)]
        maxs=[max(box[1][axis] for box in bounds) for axis in range(3)]
        if max(maxs[axis]-mins[axis] for axis in range(3))<0.05:
            # Some valid visual-only URDFs have no collision bounds; start at their origin.
            self.target=[0.0,0.0,0.0]
        else:
            self.target=[(mins[0]+maxs[0])/2,(mins[1]+maxs[1])/2,(mins[2]+maxs[2])/2]
        aspect=max(0.5,self.view.width()/max(1,self.view.height()))
        # This runs whenever a model is selected.  A compact probe is sufficient
        # for framing and makes switching models much more responsive.
        probe_w=240; probe_h=max(120,round(probe_w/aspect)); probe_aspect=probe_w/probe_h
        projection=pb.computeProjectionMatrixFOV(45,probe_aspect,0.05,30)
        model_ids=np.array([self.body,*self.scene_bodies.keys()],dtype=np.int32)
        def project_bounds(distance):
            view=pb.computeViewMatrixFromYawPitchRoll(self.target,float(distance),self.camera_yaw,self.camera_pitch,self.camera_roll,2)
            image=pb.getCameraImage(probe_w,probe_h,view,projection,renderer=pb.ER_TINY_RENDERER,flags=pb.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,physicsClientId=self.client)
            seg=np.asarray(image[4],dtype=np.int32).reshape((probe_h,probe_w))
            ids=seg & ((1<<24)-1)
            ys,xs=np.where((seg>=0)&np.isin(ids,model_ids))
            return xs,ys
        # Center from rendered visual bounds, since some models have no collision meshes.
        center_distance=max(6.0,min(12.0,self.camera_dist))
        for _ in range(3):
            xs,ys=project_bounds(center_distance)
            if not len(xs): break
            pixel_offset=(probe_h-1)/2-(ys.min()+ys.max())/2
            if abs(pixel_offset)<2: break
            visible_height=2*center_distance*math.tan(math.radians(45)/2)
            self.target[2]+=pixel_offset*visible_height/probe_h/max(0.5,math.cos(math.radians(self.camera_pitch)))
        # The first fitting distance is monotonic, so binary-search it instead
        # of rendering every 0.1 m step (previously about 100 renders per load).
        lo,hi=2.0,12.0
        self.camera_dist=hi
        mx=max(4,round(probe_w*0.02)); my=max(4,round(probe_h*0.02))
        for _ in range(8):
            distance=(lo+hi)/2
            xs,ys=project_bounds(distance)
            fits=bool(len(xs)) and xs.min()>=mx and xs.max()<probe_w-mx and ys.min()>=my and ys.max()<probe_h-my
            if fits: hi=distance
            else: lo=distance
        self.camera_dist=hi
    def render(self):
        if self.body is None:return
        w=max(480,self.view.width()); h=max(360,self.view.height())
        # Keep still images sharp; use a responsive preview while automatic rotation is running.
        preview=bool(self.auto_rotation_axis or self.animations)
        max_w,max_h=(800,600) if preview else (3840,3072)
        requested_scale=min(self.render_scale,0.6) if preview else self.render_scale
        scale=min(requested_scale,max_w/w,max_h/h)
        rw=max(320,min(max_w,round(w*scale))); rh=max(240,min(max_h,round(h*scale)))
        proj=pb.computeProjectionMatrixFOV(45,rw/rh,0.05,20); view_matrix=self._camera()
        img=pb.getCameraImage(rw,rh,view_matrix,proj,renderer=pb.ER_TINY_RENDERER,flags=pb.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
            lightDirection=[-1.0,-2.0,4.0],lightColor=[1.0,1.0,1.0],lightAmbientCoeff=0.25,lightDiffuseCoeff=0.85,lightSpecularCoeff=3.2,physicsClientId=self.client)
        self.view.segmentation=np.asarray(img[4],dtype=np.int32).reshape((rh,rw)).copy()
        pixels=np.asarray(img[2],dtype=np.uint8).reshape((rh,rw,4)).copy()
        seg=np.asarray(img[4],dtype=np.int32).reshape((rh,rw))
        pixels[:,:,:3][seg<0]=np.array([160,164,168],dtype=np.uint8)
        if self.room_colors:
            body_ids=seg & ((1<<24)-1)
            max_room_id=max(self.room_colors)
            room_palette=np.zeros((max_room_id+1,3),dtype=np.uint8)
            room_lookup=np.zeros(max_room_id+1,dtype=bool)
            for body_id,rgb in self.room_colors.items():
                room_palette[body_id]=rgb; room_lookup[body_id]=True
            valid=(seg>=0)&(body_ids<=max_room_id)
            room_mask=np.zeros(seg.shape,dtype=bool)
            room_mask[valid]=room_lookup[body_ids[valid]]
            pixels[:,:,:3][room_mask]=room_palette[body_ids[room_mask]]
        q=QImage(pixels.tobytes(),rw,rh,QImage.Format_RGBA8888).copy()
        self.view.setPixmap(QPixmap.fromImage(q).scaled(self.view.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))
        self.axis_handle.raise_()
    def _body_at_view_position(self,x,y):
        seg=self.view.segmentation; pix=self.view.pixmap()
        if seg is None or pix is None: return None
        ox=(self.view.width()-pix.width())/2; oy=(self.view.height()-pix.height())/2
        px=int((x-ox)*seg.shape[1]/pix.width()); py=int((y-oy)*seg.shape[0]/pix.height())
        if not (0<=px<seg.shape[1] and 0<=py<seg.shape[0]): return None
        value=int(seg[py,px]); return None if value<0 else value & ((1<<24)-1)
    def pick_component(self,x,y,double_click=False):
        body_id=self._body_at_view_position(x,y)
        if body_id in self.scene_bodies:
            self.selected_scene_body=body_id; self.rotation_target='scene'; self.statusBar().showMessage(f'{self.scene_bodies[body_id]} selected: drag to move or use the existing toolbar.'); return
        if self.selected_scene_body is not None:
            self.selected_scene_body=None; self.axis_handle.hide()
            for button in self.axis_rotation_buttons.values(): button.setChecked(False)
        seg=self.view.segmentation; pix=self.view.pixmap()
        if self.body is None or seg is None or pix is None:return
        # QLabel centers KeepAspectRatio pixmaps; map the tap into the actual rendered image.
        ox=(self.view.width()-pix.width())/2; oy=(self.view.height()-pix.height())/2
        px=int((x-ox)*seg.shape[1]/pix.width()); py=int((y-oy)*seg.shape[0]/pix.height())
        if not (0<=px<seg.shape[1] and 0<=py<seg.shape[0]):return
        value=int(seg[py,px])
        if value<0:return
        body_id=value & ((1<<24)-1); link=(value>>24)-1
        if body_id!=self.body:return
        self.rotation_target='bed'
        link_name=next((name for name,index in self.link_indices.items() if index==link),'')
        is_wood=bool(self.wood_shapes_by_link.get(link))
        is_bedding=any(token in link_name.lower() for token in ('mattress','pillow'))
        if double_click:
            if is_wood:
                self.selected_wood_link=link; self.selected_color_link=None; self.choose_color(); return
            if is_bedding:
                self.selected_wood_link=None; self.selected_color_link=link; self.choose_color(); return
            return
        if is_wood:
            self.selected_wood_link=link
            self.selected_color_link=None
            if not self.pick_joint_by_link.get(link):
                message=(f'\u062a\u0645 \u062a\u062d\u062f\u064a\u062f {link_name or "\u0627\u0644\u062c\u0632\u0621 \u0627\u0644\u062e\u0634\u0628\u064a"} \u061b \u0627\u0646\u0642\u0631 \u0645\u0631\u062a\u064a\u0646 \u0644\u062a\u063a\u064a\u064a\u0631 \u0627\u0644\u062a\u0634\u0637\u064a\u0628.' if self.language=='ar' else f'{link_name or "Wood component"} selected; double-click to change its finish.')
                self.statusBar().showMessage(message); return
        if is_bedding:
            self.selected_wood_link=None
            self.selected_color_link=link
            if not self.pick_joint_by_link.get(link):
                message=(f'\u062a\u0645 \u062a\u062d\u062f\u064a\u062f {link_name} \u061b \u0627\u0646\u0642\u0631 \u0645\u0631\u062a\u064a\u0646 \u0644\u062a\u063a\u064a\u064a\u0631 \u0627\u0644\u0644\u0648\u0646.' if self.language=='ar' else f'{link_name} selected; double-click to change its color.')
                self.statusBar().showMessage(message); return
        joint=self.pick_joint_by_link.get(link)
        if joint:
            i,name,lo,hi=joint
            now=pb.getJointState(self.body,i,physicsClientId=self.client)[0]
            target=hi if abs(now-lo)<abs(now-hi) else lo
            self._animate_joint_to(i,target)
            self.statusBar().showMessage(self._joint_text(name)[0]); return
    def begin_component_interaction(self,x,y):
        body_id=self._body_at_view_position(x,y)
        if body_id in self.scene_bodies:
            self.selected_scene_body=body_id; self.rotation_target='scene'
        elif self.selected_scene_body is not None:
            self.selected_scene_body=None; self.axis_handle.hide()
            for button in self.axis_rotation_buttons.values(): button.setChecked(False)
    def choose_color(self):
        if self.body is not None and self.selected_wood_link is not None:
            self._choose_wood_finish(); return
        if self.body is None or self.selected_color_link is None:
            self.statusBar().showMessage('Select a pillow or mattress first.'); return
        color=QColorDialog.getColor(QColor('#1f5ed9'),self,'Choose item color')
        if not color.isValid(): return
        rgba=[color.redF(),color.greenF(),color.blueF(),1.0]
        pb.changeVisualShape(self.body,self.selected_color_link,rgbaColor=rgba,textureUniqueId=-1,physicsClientId=self.client)
        self.color_changed=True
        self.render(); self.statusBar().showMessage('Color updated for the selected item.')
    def _prepare_visual_urdf(self):
        """Separate wood visuals and classify metal visuals from the package metadata."""
        wood_tokens=('wood','oak','timber','veneer','plywood','interior')
        try:
            root=ET.parse(self.active.urdf).getroot()
        except (OSError,ET.ParseError):
            raise ValueError(f'Could not read model URDF: {self.active.urdf}')
        wood_meshes={}; metal_visuals={}
        metal_tokens=('steel','metal','silver','chrome','alumin','iron','brass','gold','copper','alloy')
        for element in root.findall('link'):
            link_name=element.get('name','')
            names=set(); wood_visuals=[]; other_visuals=[]; flagged=[]
            for visual in element.findall('visual'):
                mesh=visual.find('./geometry/mesh')
                mesh_name=Path(mesh.get('filename','')).name.lower() if mesh is not None else ''
                material=visual.find('material')
                material_name=(material.get('name','').lower() if material is not None else '')
                is_wood=any(token in material_name for token in wood_tokens) or any(token in mesh_name for token in wood_tokens)
                metal_names=material_name+' '+mesh_name+' '+link_name.lower()
                if mesh is not None:
                    mesh_path=(self.active.urdf.parent/mesh.get('filename','')).resolve()
                    try:
                        with mesh_path.open('r',encoding='utf-8',errors='replace') as mesh_source:
                            metal_names+=' '+' '.join(line.split(maxsplit=1)[1].strip() for line in mesh_source if line.lower().startswith('usemtl '))
                    except OSError: pass
                is_metal=any(token in metal_names for token in metal_tokens)
                flagged.append((is_wood,is_metal))
                if is_wood:
                    wood_visuals.append(visual)
                    if mesh_name: names.add(mesh_name)
                else: other_visuals.append(visual)
            if not names: continue
            wood_meshes[link_name]=names
            if wood_visuals and other_visuals:
                child_name=f'{link_name}__other_visuals'; suffix=2
                existing={item.get('name') for item in root.findall('link')}
                while child_name in existing:
                    child_name=f'{link_name}__other_visuals_{suffix}'; suffix+=1
                metal_indices=[i for i,(_,is_metal) in enumerate(row for row in flagged if not row[0]) if is_metal]
                if metal_indices: metal_visuals[child_name]=metal_indices
                child=ET.Element('link',{'name':child_name})
                inertial=ET.SubElement(child,'inertial'); ET.SubElement(inertial,'mass',{'value':'0.001'})
                ET.SubElement(inertial,'inertia',{'ixx':'0.000001','ixy':'0','ixz':'0','iyy':'0.000001','iyz':'0','izz':'0.000001'})
                for visual in other_visuals:
                    element.remove(visual); child.append(deepcopy(visual))
                joint=ET.Element('joint',{'name':f'{child_name}_fixed','type':'fixed'})
                ET.SubElement(joint,'parent',{'link':link_name}); ET.SubElement(joint,'child',{'link':child_name})
                insert_at=next((i for i,item in enumerate(list(root)) if item.tag=='joint'),len(root))
                root.insert(insert_at,child); root.insert(insert_at+1,joint)
            else:
                metal_indices=[i for i,(_,is_metal) in enumerate(flagged) if is_metal]
                if metal_indices: metal_visuals[link_name]=metal_indices
        # A generated URDF in the OS temp folder must use absolute paths for package assets.
        for mesh in root.findall('.//mesh'):
            filename=mesh.get('filename','')
            if filename and not Path(filename).is_absolute(): mesh.set('filename',str((self.active.urdf.parent/filename).resolve()))
        for texture in root.findall('.//texture'):
            filename=texture.get('filename','')
            if filename and not Path(filename).is_absolute(): texture.set('filename',str((self.active.urdf.parent/filename).resolve()))
        handle=tempfile.NamedTemporaryFile(prefix='furniture-view-',suffix='.urdf',delete=False)
        path=Path(handle.name); handle.close()
        try: ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)
        except Exception:
            path.unlink(missing_ok=True); raise
        return path,wood_meshes,metal_visuals
    def _apply_metal_finish(self):
        """Give metal visuals strong specular reflections without shining fabric or wood."""
        if self.body is None: return
        base_name=self._base_link_name()
        colors={}; counters={}
        for shape in pb.getVisualShapeData(self.body,physicsClientId=self.client) or ():
            link=int(shape[1]); index=counters.get(link,0); counters[link]=index+1
            colors[(link,index)]=shape[7]
        for name,shape_indices in self.metal_shapes_by_link.items():
            link=-1 if name==base_name else self.link_indices.get(name)
            if link is None: continue
            for shape_index in shape_indices:
                rgba=colors.get((link,shape_index),(0.55,0.58,0.62,1.0))
                brighter=[min(0.98,max(0.0,float(rgba[i])*1.35+0.02)) for i in range(3)]+[float(rgba[3])]
                try: pb.changeVisualShape(self.body,link,shapeIndex=shape_index,rgbaColor=brighter,specularColor=[1.0,1.0,1.0],physicsClientId=self.client)
                except Exception: pass
    def _tint_white_mattresses(self):
        """Give white mattress meshes a soft blue tint while retaining their textures."""
        if self.body is None: return
        by_index={index:name.lower() for name,index in self.link_indices.items()}
        by_index[-1]=self._base_link_name().lower()
        counters={}
        for shape in pb.getVisualShapeData(self.body,physicsClientId=self.client) or ():
            link=int(shape[1]); shape_index=counters.get(link,0); counters[link]=shape_index+1
            filename=shape[4].decode('utf-8','ignore') if isinstance(shape[4],bytes) else str(shape[4] or '')
            mesh_name=Path(filename.replace('\\','/')).name.lower()
            link_name=by_index.get(link,'')
            is_mattress=('mattress' in link_name or 'trundle' in link_name or
                         (link_name in ('lower','upper') and mesh_name.startswith(link_name+'_')))
            if 'white' in mesh_name and is_mattress:
                pb.changeVisualShape(self.body,link,shapeIndex=shape_index,rgbaColor=[0.48,0.68,0.88,1.0],physicsClientId=self.client)
    def _find_wood_visual_shapes(self,wood_meshes):
        """Map each wood-only PyBullet link to its local visual shape indices."""
        by_index={index:name for name,index in self.link_indices.items()}
        # PyBullet's shapeIndex is the per-link order, including duplicate mesh filenames.
        shapes=pb.getVisualShapeData(self.body,physicsClientId=self.client)
        result={}
        counters={}
        for shape in shapes:
            link=shape[1]; local_index=counters.get(link,0); counters[link]=local_index+1
            link_name=by_index.get(link,self._base_link_name() if link==-1 else '')
            filename=shape[4].decode('utf-8','ignore') if isinstance(shape[4],bytes) else str(shape[4] or '')
            basename=Path(filename.replace('\\','/')).name.lower()
            if wood_meshes.get(link_name) and (not basename or basename in wood_meshes[link_name]):
                result.setdefault(link,[]).append(local_index)
        return result
    def _base_link_name(self):
        try:
            return ET.parse(self.active.urdf).getroot().find('link').get('name','')
        except (OSError,ET.ParseError,AttributeError):
            return ''
    def _wood_texture_id(self):
        package=str(self.active.db.parent.resolve())
        if package in self.wood_texture_ids: return self.wood_texture_ids[package]
        root=Path(__file__).resolve().parent.parent
        candidates=sorted(path for path in root.rglob('*.png') if any(tag in path.stem.lower() for tag in ('oak','wood','grain')) and 'texture' in str(path.parent).lower())
        if not candidates: return -1
        try:
            texture=pb.loadTexture(str(candidates[0]),physicsClientId=self.client)
        except TypeError:
            texture=pb.loadTexture(str(candidates[0]))
        self.wood_texture_ids[package]=texture
        return texture
    def _choose_wood_finish(self):
        if self.selected_wood_link not in self.wood_shapes_by_link: return
        arabic=self.language=='ar'
        title='اختر تشطيب الخشب' if arabic else 'Choose a wood finish'
        note_text='اختر ملمس الخشب ولونه لهذا الجزء.' if arabic else 'Select a grain texture and color tint for this component.'
        labels={'Natural oak':'خشب بلوط طبيعي','Honey oak':'بلوط عسلي','Walnut':'جوز','Light ash':'رمادي فاتح'}
        dialog=QDialog(self); dialog.setWindowTitle(title); dialog.setModal(True)
        if arabic: dialog.setLayoutDirection(Qt.RightToLeft)
        layout=QVBoxLayout(dialog)
        note=QLabel(note_text); note.setWordWrap(True); layout.addWidget(note)
        options=(('Natural oak','#f3d39a',(1.0,1.0,1.0,1.0)),('Honey oak','#d89b50',(0.96,0.68,0.36,1.0)),('Walnut','#754528',(0.55,0.32,0.20,1.0)),('Light ash','#d7d1c3',(0.84,0.84,0.78,1.0)))
        for label,swatch,tint in options:
            button=QPushButton(labels[label] if arabic else label); button.setStyleSheet(f'QPushButton{{background:{swatch};color:#17202a;padding:8px;text-align:left;border:1px solid #8794a1;border-radius:4px}}')
            button.clicked.connect(lambda checked=False,color=tint,d=dialog:self._apply_wood_finish(color,self._wood_texture_id(),d)); layout.addWidget(button)
        custom_label='لون مخصص موحد…' if arabic else 'Custom solid color…'
        custom=QPushButton(custom_label); custom.clicked.connect(lambda checked=False,d=dialog:self._choose_custom_wood_color(d)); layout.addWidget(custom)
        cancel=QPushButton(self.t('cancel')); cancel.clicked.connect(dialog.reject); layout.addWidget(cancel)
        dialog.exec()
    def _choose_custom_wood_color(self,dialog):
        title='اختر لوناً مخصصاً للخشب' if self.language=='ar' else 'Choose a custom wood color'
        color=QColorDialog.getColor(QColor('#b47a45'),dialog,title)
        if color.isValid():
            self._apply_wood_finish((color.redF(),color.greenF(),color.blueF(),1.0),-1,dialog)
    def _apply_wood_finish(self,rgba,texture_id,dialog=None):
        if self.body is None or self.selected_wood_link is None: return
        link=self.selected_wood_link
        for shape_index in self.wood_shapes_by_link.get(link,[]):
            pb.changeVisualShape(self.body,link,shapeIndex=shape_index,rgbaColor=rgba,textureUniqueId=texture_id,physicsClientId=self.client)
        self.color_changed=True
        self.render()
        link_name=next((name for name,index in self.link_indices.items() if index==link),self._base_link_name())
        self.statusBar().showMessage(f'Wood finish updated: {link_name}.')
        if dialog is not None: dialog.accept()
    def _animate(self):
        if not self.animations:self.timer.stop(); return
        done=[]
        now=time.monotonic()
        for idx,(start,target,started_at,duration) in list(self.animations.items()):
            progress=max(0.0,min(1.0,(now-started_at)/duration))
            eased=progress*progress*progress*(progress*(progress*6.0-15.0)+10.0)
            value=start+(target-start)*eased
            pb.resetJointState(self.body,idx,value,physicsClientId=self.client)
            self.structure_bounds_cache=None
            self.animations[idx]=(start,target,started_at,duration)
            for joint,slider in self.controls:
                if joint==idx:
                    meta=next((j for j in self.joints if j[0]==idx),None)
                    if meta and meta[3]>meta[2]:
                        slider.blockSignals(True); slider.setValue(round((value-meta[2])/(meta[3]-meta[2])*1000)); slider.blockSignals(False)
            value_label=self.control_value_labels.get(idx)
            if value_label: value_label.setText(f'{value:.2f} m')
            if progress>=1: done.append(idx)
        for idx in done:self.animations.pop(idx,None)
        self.render()
    def drag_scene_object(self,dx,dy):
        if self.selected_scene_body is None: return
        position,orientation=pb.getBasePositionAndOrientation(self.selected_scene_body,physicsClientId=self.client)
        updated=(position[0]+dx*0.002,position[1],max(0,position[2]-dy*0.002))
        pb.resetBasePositionAndOrientation(self.selected_scene_body,updated,orientation,physicsClientId=self.client); self.render()
    def _rotate_scene_body(self,body,axis,amount):
        position,orientation=pb.getBasePositionAndOrientation(body,physicsClientId=self.client)
        radians=math.radians(amount); euler={'x':(radians,0,0),'y':(0,radians,0),'z':(0,0,radians)}[axis]
        updated=pb.multiplyTransforms((0,0,0),pb.getQuaternionFromEuler(euler),(0,0,0),orientation)[1]
        pb.resetBasePositionAndOrientation(body,position,updated,physicsClientId=self.client); self.render()
    def _drop_axis_handle(self,axis,handle_rect):
        body=self._body_at_view_position(handle_rect.center().x(),handle_rect.center().y())
        if body in self.scene_bodies:
            self.selected_scene_body=body; self._rotate_scene_body(body,axis.lower(),15); self.axis_handle.hide()
            for button in self.axis_rotation_buttons.values(): button.setChecked(False)
            self.statusBar().showMessage(f'{self.scene_bodies[body]} selected and rotated around {axis}.')
    def resizeEvent(self,e):
        super().resizeEvent(e); self.render()
    def rotate(self,yaw,pitch,roll=0):
        if self.selected_scene_body is not None: self._rotate_scene_body(self.selected_scene_body,'z',yaw+roll+pitch); return
        self.camera_yaw=(self.camera_yaw+yaw)%360; self.camera_pitch=max(-89,min(89,self.camera_pitch+pitch)); self.camera_roll=(self.camera_roll+roll)%360; self.render()
    def zoom(self,f):
        self.camera_dist=max(2,min(12,self.camera_dist*f)); self.render()
    def preset(self,k):
        self.camera_pitch=-89 if k=='top' else 89 if k=='bottom' else -15
        # presets retain real camera/world orientation; geometry remains unmirrored
        self.camera_yaw={'front':0,'back':180,'left':90,'right':-90,'top':0,'bottom':0,'3d':45}.get(k,self.camera_yaw); self.render()
    def reset_model(self):
        if self.color_changed:
            index=next((i for i,row in enumerate(self.visible_rows) if row==self.active),-1)
            if index>=0: self.select_model(index)
            return
        self.camera_yaw=45; self.camera_pitch=-12; self.camera_roll=0
        if self.body is not None:
            pb.resetBasePositionAndOrientation(self.body,(0,0,0),(0,0,0,1),physicsClientId=self.client)
        self.rotation_timer.stop(); self.rotation_timer.setInterval(16); self.auto_rotation_axis=None; self.auto_rotation_body=None; self._rotation_last_tick=0.0
        for button in self.axis_rotation_buttons.values(): button.setChecked(False)
        joint_meta={idx:(name,lo,hi) for idx,name,lo,hi in self.joints}
        for idx,s in self.controls:
            name,lo,hi=joint_meta[idx]; home=self._joint_home(name,lo,hi)
            value=lo if home is None else home
            self._animate_joint_to(idx,value)
        if not self.animations: self.timer.stop()
        self._fit_camera()
        self.render()
    def set_language(self,lang):
        self.language=lang; self.setLayoutDirection(Qt.RightToLeft if lang=='ar' else Qt.LeftToRight); self.view.setLayoutDirection(Qt.LeftToRight); self._menus(); self._relabel(); self._populate_library()
        if self.active: self.model_title.setText(self._localized_name(self.active)); self._dimension_widgets(); self._joint_widgets()
    def _image_for(self,key):
        self.preset(key); self.render(); return self.view.pixmap().toImage() if self.view.pixmap() else QImage()
    def _compose(self,printer):
        painter=QPainter(printer); rect=printer.pageRect(QPrinter.Unit.DevicePixel)
        keys=[k for k,a in self.print_views.items() if a.isChecked() and k!='all']
        if 'all' in self.print_views and self.print_views['all'].isChecked(): keys=['front','back','left','right','top','bottom','3d']
        if not keys: keys=['current']
        saved=(self.camera_yaw,self.camera_pitch,self.camera_roll,self.camera_dist,[pb.getJointState(self.body,i,physicsClientId=self.client)[0] for i,_,_,_ in self.joints]) if self.body is not None else None
        for n,key in enumerate(keys):
            if n: printer.newPage()
            if self.closed_action.isChecked() and self.body is not None:
                for i,_,_,_ in self.joints: pb.resetJointState(self.body,i,0,physicsClientId=self.client)
                self.structure_bounds_cache=None
            if key not in ('current','all'): self.preset(key)
            self.render(); painter.setPen(Qt.black); painter.drawText(30,40,self._localized_name(self.active) if self.active else 'Furniture')
            title=self.t(key); painter.drawText(30,70,title)
            pix=self.view.pixmap()
            if pix: painter.drawPixmap(30,90,int(rect.width()*0.68),int(rect.height()*0.62),pix)
            y=int(rect.height()*0.70)
            painter.drawText(30,y,self.t('warning'))
            try:
                c=sqlite3.connect('file:'+self.active.db.resolve().as_posix()+'?mode=ro',uri=True)
                rs=c.execute('SELECT COALESCE(t.label,d.dimension_key)||\': \'||d.value_text||\' \'||d.unit FROM dimensions d LEFT JOIN dimension_text t ON t.model_id=d.model_id AND t.dimension_key=d.dimension_key AND t.lang=? WHERE d.model_id=? ORDER BY d.sort_order',(self.language,self.active.ident)).fetchall(); c.close()
                for j,(line,) in enumerate(rs[:12]): painter.drawText(30,y+28+j*22,line)
            except Exception: pass
        painter.end()
        if saved and self.body is not None:
            self.camera_yaw,self.camera_pitch,self.camera_roll,self.camera_dist=saved[:4]
            for (i,_,_,_),val in zip(self.joints,saved[4]): pb.resetJointState(self.body,i,val,physicsClientId=self.client)
            self.structure_bounds_cache=None
            for (i,slider),(joint,val) in zip(self.controls,zip(self.joints,saved[4])):
                if joint[0]==i and joint[3]>joint[2]:
                    slider.blockSignals(True); slider.setValue(round((val-joint[2])/(joint[3]-joint[2])*1000)); slider.blockSignals(False)
        self.render()
    def preview(self):
        printer=QPrinter(QPrinter.HighResolution); dlg=QPrintPreviewDialog(printer,self); dlg.paintRequested.connect(self._compose); dlg.exec()
    def print_dialog(self):
        printer=QPrinter(QPrinter.HighResolution); dlg=QPrintDialog(printer,self)
        if dlg.exec(): self._compose(printer)
    def export(self,kind):
        if kind=='pdf': path,_=QFileDialog.getSaveFileName(self,self.t('pdf'),str(self.root/'furniture-views.pdf'),'PDF (*.pdf)')
        else: path=QFileDialog.getExistingDirectory(self,self.t('png'),str(self.root))
        if not path:return
        if kind=='pdf':
            pr=QPrinter(QPrinter.HighResolution); pr.setOutputFormat(QPrinter.OutputFormat.PdfFormat); pr.setOutputFileName(path); self._compose(pr)
        else:
            key=next((k for k,a in self.print_views.items() if a.isChecked() and k not in ('current','all')), 'front')
            self._image_for(key).save(str(Path(path)/(self.active.name.replace(' ','_')+'_'+key+'.png')))
    def closeEvent(self,e): pb.disconnect(self.client); e.accept()

def main():
    app=QApplication(sys.argv); app.setStyle('Fusion'); app.setStyleSheet(STYLE); root=Path(__file__).resolve().parents[1]
    args=[Path(x) for x in sys.argv[1:]] or [root/'models']
    win=Viewer(args); win.showMaximized(); win.raise_(); win.activateWindow(); QTimer.singleShot(150,win.activateWindow); sys.exit(app.exec())
if __name__=='__main__': main()
