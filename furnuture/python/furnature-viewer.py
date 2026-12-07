"""Database driven furniture viewer. All geometry is supplied by URDF packages."""
from __future__ import annotations
import os, sys, sqlite3, math, configparser, time
from urllib.parse import quote_plus
from pathlib import Path
from dataclasses import dataclass
from PySide6.QtCore import Qt, QTimer, QEvent, QSize, QPoint, QUrl
from PySide6.QtGui import QAction, QImage, QPixmap, QPainter, QPageSize, QPen, QIcon, QColor, QDesktopServices
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QSlider, QVBoxLayout, QHBoxLayout, QGridLayout,
    QSplitter, QScrollArea, QFileDialog, QMessageBox, QMenu, QComboBox, QToolBar,
    QGroupBox, QFormLayout, QCheckBox, QFrame, QToolButton, QDialog, QStackedWidget)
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
        'search':'Search Amazon', 'note':'Amazon search link only. Check grade, dimensions, seller and load rating before purchase.',
        'frame':'Main frame', 'frame_spec':'Welded mild-steel square tube with a matte charcoal powder-coat finish. Have tube size and wall thickness engineered for intended loads.',
        'front':'Drawer fronts', 'front_spec':'18 mm oak-veneered cabinet plywood with sealed edges and a clear water-based finish.',
        'box':'Drawer boxes', 'box_spec':'12 mm birch plywood sides with 6 mm plywood bottoms; select runners to fit the actual drawer depth and load.',
        'ladder':'Ladder and supports', 'ladder_spec':'Steel tube or formed steel with securely fixed anti-slip treads and rated frame fasteners.',
        'deck':'Bed deck / slats', 'deck_spec':'Kiln-dried hardwood slats or structural plywood with ventilation gaps, sized for the span and load.',
        'hardware':'Fasteners and finish', 'hardware_spec':'Structural bolts and washers sized for the frame; powder-coat steel and seal cut wood edges.'
    },
    'ar': {
        'button':'\u0627\u0644\u0645\u0648\u0627\u062f', 'title':'\u0627\u0642\u062a\u0631\u0627\u062d\u0627\u062a \u0627\u0644\u0645\u0648\u0627\u062f',
        'intro':'\u0645\u0648\u0627\u062f \u0645\u0642\u062a\u0631\u062d\u0629 \u0644\u0644\u0647\u064a\u0643\u0644 \u0648\u0627\u0644\u0623\u062f\u0631\u0627\u062c \u0648\u0627\u0644\u0623\u062c\u0632\u0627\u0621 \u0627\u0644\u0645\u062a\u062d\u0631\u0643\u0629. \u062a\u062d\u0642\u0642 \u0645\u0646 \u0627\u0644\u0623\u0628\u0639\u0627\u062f \u0648\u062a\u062d\u0645\u0644 \u0627\u0644\u0623\u062d\u0645\u0627\u0644 \u0648\u0627\u0644\u0645\u062a\u0637\u0644\u0628\u0627\u062a \u0627\u0644\u0645\u062d\u0644\u064a\u0629 \u0642\u0628\u0644 \u0627\u0644\u062a\u0646\u0641\u064a\u0630.',
        'search':'\u0628\u062d\u062b \u0641\u064a Amazon', 'note':'\u0631\u0627\u0628\u0637 \u0628\u062d\u062b \u0641\u0642\u0637. \u062a\u062d\u0642\u0642 \u0645\u0646 \u0627\u0644\u062c\u0648\u062f\u0629 \u0648\u0627\u0644\u0645\u0642\u0627\u0633\u0627\u062a \u0648\u0627\u0644\u0628\u0627\u0626\u0639 \u0648\u062a\u062d\u0645\u0644 \u0627\u0644\u0623\u062d\u0645\u0627\u0644 \u0642\u0628\u0644 \u0627\u0644\u0634\u0631\u0627\u0621.',
        'frame':'\u0627\u0644\u0647\u064a\u0643\u0644 \u0627\u0644\u0631\u0626\u064a\u0633\u064a', 'frame_spec':'\u0623\u0646\u0628\u0648\u0628 \u0645\u0631\u0628\u0639 \u0645\u0646 \u0627\u0644\u062d\u062f\u064a\u062f \u0627\u0644\u0645\u0644\u062d\u0648\u0645 \u0645\u0639 \u0637\u0644\u0627\u0621 \u0628\u0648\u062f\u0631\u0629 \u0641\u062d\u0645\u064a. \u064a\u062d\u062f\u062f \u0645\u0647\u0646\u062f\u0633 \u0645\u0642\u0627\u0633 \u0627\u0644\u0623\u0646\u0628\u0648\u0628 \u0648\u0633\u0645\u0643 \u0627\u0644\u062c\u062f\u0627\u0631 \u0628\u062d\u0633\u0628 \u0627\u0644\u0623\u062d\u0645\u0627\u0644.',
        'front':'\u0648\u0627\u062c\u0647\u0627\u062a \u0627\u0644\u0623\u062f\u0631\u0627\u062c', 'front_spec':'\u062e\u0634\u0628 \u0631\u0642\u0627\u0626\u0642 \u062e\u0632\u0627\u0626\u0646 \u0628\u0642\u0634\u0631 \u0633\u0646\u062f\u064a\u0627\u0646 \u0633\u0645\u0643 18 \u0645\u0645\u060c \u0645\u0639 \u062d\u0648\u0627\u0641 \u0645\u062d\u0643\u0645\u0629 \u0648\u0637\u0644\u0627\u0621 \u0645\u0627\u0626\u064a \u0634\u0641\u0627\u0641.',
        'box':'\u0635\u0646\u0627\u062f\u064a\u0642 \u0627\u0644\u0623\u062f\u0631\u0627\u062c', 'box_spec':'\u062c\u0648\u0627\u0646\u0628 \u062e\u0634\u0628 \u0628\u0631\u0642\u064a\u0642 \u0633\u0645\u0643 12 \u0645\u0645 \u0648\u0642\u0627\u0639 6 \u0645\u0645. \u0627\u062e\u062a\u0631 \u0645\u0646\u0632\u0644\u0642\u0627\u062a \u062a\u0646\u0627\u0633\u0628 \u0627\u0644\u0639\u0645\u0642 \u0648\u0627\u0644\u062d\u0645\u0644 \u0627\u0644\u0641\u0639\u0644\u064a.',
        'ladder':'\u0627\u0644\u0633\u0644\u0645 \u0648\u0627\u0644\u062f\u0639\u0627\u0645\u0627\u062a', 'ladder_spec':'\u0623\u0646\u0628\u0648\u0628 \u062d\u062f\u064a\u062f\u064a \u0623\u0648 \u062d\u062f\u064a\u062f \u0645\u0634\u0643\u0644 \u0645\u0639 \u062f\u0631\u062c\u0627\u062a \u0645\u062b\u0628\u062a\u0629 \u0645\u0627\u0646\u0639\u0629 \u0644\u0644\u0627\u0646\u0632\u0644\u0627\u0642 \u0648\u0645\u062b\u0628\u062a\u0627\u062a \u0645\u0646\u0627\u0633\u0628\u0629.',
        'deck':'\u0633\u0637\u062d \u0627\u0644\u0633\u0631\u064a\u0631 \u0648\u0627\u0644\u0634\u0631\u0627\u0626\u062d', 'deck_spec':'\u0634\u0631\u0627\u0626\u062d \u062e\u0634\u0628\u064a\u0629 \u0645\u062c\u0641\u0641\u0629 \u0623\u0648 \u0644\u0648\u062d\u0627\u062a \u0647\u064a\u0643\u0644\u064a\u0629 \u0645\u0639 \u0641\u062c\u0648\u0627\u062a \u062a\u0647\u0648\u064a\u0629\u060c \u0648\u0628\u062d\u062c\u0645 \u0645\u0646\u0627\u0633\u0628 \u0644\u0644\u0645\u0633\u0627\u0641\u0629 \u0648\u0627\u0644\u062d\u0645\u0644.',
        'hardware':'\u0627\u0644\u0645\u062b\u0628\u062a\u0627\u062a \u0648\u0627\u0644\u062a\u0634\u0637\u064a\u0628', 'hardware_spec':'\u0628\u0631\u0627\u063a\u064a \u0648\u0648\u0627\u0634\u0631\u0627\u062a \u0647\u064a\u0643\u0644\u064a\u0629 \u0645\u0646\u0627\u0633\u0628\u0629 \u0644\u0644\u0647\u064a\u0643\u0644\u061b \u0637\u0644\u0627\u0621 \u0628\u0648\u062f\u0631\u0629 \u0644\u0644\u062d\u062f\u064a\u062f \u0648\u062d\u0645\u0627\u064a\u0629 \u062d\u0648\u0627\u0641 \u0627\u0644\u062e\u0634\u0628.'
    }
}

BUILD_TEXT = {
    'en': {
        'button':'Build', 'title':'Build the frame',
        'intro':'Step-by-step assembly order for a steel bunk-bed frame. This is a process guide, not a fabrication drawing: an engineer must specify member sizes, wall thickness, connections, welds, openings and rated loads before cutting steel.',
        'steps':[
            ('Approve the frame design','Have a qualified structural engineer prepare and approve a dimensioned drawing and cut list. It must specify tube section and wall thickness, connection details, bracing, weld or bolt requirements and intended loads.'),
            ('Prepare and label the steel','Use the approved cut list to cut the square steel tube for the posts, long side rails, end rails, deck crossmembers, ladder supports and specified braces. Label each piece, deburr edges and check lengths.'),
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
    'en': {'target':'Target', 'provisional':'Provisional', 'verified':'Verified'},
    'ar': {
        'target':'\u0645\u0633\u062a\u0647\u062f\u0641',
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
    def __init__(self, picked, parent=None):
        super().__init__(parent); self.picked=picked; self.segmentation=None; self.setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
    def mousePressEvent(self,event):
        self.picked(event.position().x(),event.position().y()); event.accept()
    def event(self,event):
        if event.type()==QEvent.Type.TouchBegin and event.points():
            p=event.points()[0].position(); self.picked(p.x(),p.y()); event.accept(); return True
        return super().event(event)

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
QFrame#stage { background: #000000; border: 1px solid #233c5f; border-radius: 9px; }
QFrame#materialsPage { background: #edf3fa; border: 1px solid #bac9dc; border-radius: 8px; }
QLabel#materialsHeading { color: #102847; font-size: 23px; font-weight: 800; }
QLabel#materialsIntro { color: #415672; font-size: 13px; }
QFrame#materialCard { background: white; border: 1px solid #cfdae8; border-radius: 9px; }
QLabel#materialName { color: #17385f; font-size: 16px; font-weight: 800; }
QLabel#materialSpec { color: #354b65; }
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
        self.language=self._language(); self.rows=[]; self.active=None; self.client=pb.connect(pb.DIRECT)
        self.body=None; self.joints=[]; self.link_indices={}; self.pick_joint_by_link={}; self.controls=[]; self.camera_yaw=45; self.camera_pitch=-12; self.camera_roll=0; self.camera_dist=4.6; self.target=[0,0,1.1]
        self.timer=QTimer(self); self.timer.timeout.connect(self._animate); self.animations={}
        self.auto_rotation_axis=None; self.axis_rotation_buttons={}; self._rotation_last_tick=0.0
        self.rotation_timer=QTimer(self); self.rotation_timer.setTimerType(Qt.TimerType.PreciseTimer); self.rotation_timer.setInterval(16); self.rotation_timer.timeout.connect(self._auto_rotate)
        self._build(); self.scan()
    def t(self,k): return TR[self.language].get(k,k)
    def _language(self):
        p=self.root/'config'/'.common-env'; vals={}
        if p.exists():
            for line in p.read_text(encoding='utf-8').splitlines():
                if '=' in line and not line.lstrip().startswith('#'):
                    k,v=line.split('=',1); vals[k.strip()]=v.strip()
        return vals.get('LANGUAGE','en') if vals.get('LANGUAGE','en') in ('en','ar') else 'en'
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
        self.view=ModelView(self.pick_component); self.view.setMinimumSize(500,400); self.view.setStyleSheet('background:#000;border:0')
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
        header_layout.addStretch()
        self.library_btn=QToolButton(); self.library_btn.setObjectName('headerButton'); self.library_btn.setText('Library'); self.library_btn.setToolTip(self.t('library')); self.library_btn.clicked.connect(self.library_dialog.show); header_layout.addWidget(self.library_btn)
        self.controls_btn=QToolButton(); self.controls_btn.setObjectName('headerButton'); self.controls_btn.setText('Move'); self.controls_btn.setToolTip(self.t('movement')); self.controls_btn.clicked.connect(self.controls_dialog.show); header_layout.addWidget(self.controls_btn)
        self.dimensions_btn=QToolButton(); self.dimensions_btn.setObjectName('headerButton'); self.dimensions_btn.setText('Info'); self.dimensions_btn.setToolTip(self.t('dimensions')); self.dimensions_btn.clicked.connect(self.dim_dialog.show); header_layout.addWidget(self.dimensions_btn)
        self.material_btn=QToolButton(); self.material_btn.setObjectName('headerButton'); self.material_btn.setCheckable(True); self.material_btn.setToolTip('Show recommended construction materials'); self.material_btn.clicked.connect(self._toggle_materials); header_layout.addWidget(self.material_btn)
        self.build_dialog=self._make_build_dialog()
        self.build_btn=QToolButton(); self.build_btn.setObjectName('headerButton'); self.build_btn.clicked.connect(self._show_build_dialog); header_layout.addWidget(self.build_btn)
        self.language_btn=QToolButton(); self.language_btn.setObjectName('headerButton'); self.language_btn.setToolTip('Change interface language'); self.language_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup); header_layout.addWidget(self.language_btn)
        self.print_btn=QToolButton(); self.print_btn.setObjectName('headerButton'); self.print_btn.setToolTip('Print or export furniture views'); self.print_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup); header_layout.addWidget(self.print_btn)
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
            ('frame','frame_spec',0,'2x2 square mild steel tubing powder coated'),
            ('front','front_spec',1,'18mm oak veneered plywood cabinet grade'),
            ('box','box_spec',2,'12mm birch plywood and 6mm plywood sheet'),
            ('ladder','ladder_spec',3,'steel anti slip stair tread tube hardware'),
            ('deck','deck_spec',4,'kiln dried hardwood bed slats structural plywood'),
            ('hardware','hardware_spec',5,'structural bolts washers furniture powder coat')]
        sample_sheet=QPixmap(str(self.root/'assets'/'material-samples.png'))
        tile_width=sample_sheet.width()//3 if not sample_sheet.isNull() else 0
        tile_height=sample_sheet.height()//2 if not sample_sheet.isNull() else 0
        for name,spec,tile,query in cards:
            card=QFrame(); card.setObjectName('materialCard')
            row=QHBoxLayout(card); row.setContentsMargins(12,10,12,10); row.setSpacing(13)
            material_image=QLabel(); material_image.setObjectName('materialImage'); material_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
            if tile_width and tile_height:
                sample=sample_sheet.copy((tile%3)*tile_width,(tile//3)*tile_height,tile_width,tile_height)
                material_image.setPixmap(sample.scaled(material_image.sizeHint(),Qt.AspectRatioMode.KeepAspectRatioByExpanding,Qt.TransformationMode.SmoothTransformation))
                material_image.setToolTip(words[name])
            row.addWidget(material_image,0,Qt.AlignmentFlag.AlignTop)
            info=QVBoxLayout(); info.setSpacing(4)
            heading=QLabel(words[name]); heading.setObjectName('materialName'); info.addWidget(heading)
            detail=QLabel(words[spec]); detail.setObjectName('materialSpec'); detail.setWordWrap(True); info.addWidget(detail)
            info.addStretch(1); row.addLayout(info,1)
            button=QPushButton(words['search']); button.setToolTip(query); button.clicked.connect(lambda checked=False,q=query:QDesktopServices.openUrl(QUrl('https://www.amazon.com/s?k='+quote_plus(q))))
            row.addWidget(button,0,Qt.AlignmentFlag.AlignVCenter)
            rows.addWidget(card)
        rows.addStretch(1); scroll.setWidget(host); outer.addWidget(scroll,1)
        note=QLabel(words['note']); note.setWordWrap(True); note.setStyleSheet('color:#596b80;font-size:11px'); outer.addWidget(note)
        page.setLayoutDirection(Qt.RightToLeft if self.language=='ar' else Qt.LeftToRight)
        return page
    def _toggle_materials(self,checked):
        self.viewer_stack.setCurrentWidget(self.materials_page if checked else self.view)
    def _make_build_dialog(self):
        words=BUILD_TEXT[self.language]
        dialog=QDialog(self); dialog.setWindowTitle(words['title']); dialog.resize(760,760); dialog.setModal(False)
        layout=QVBoxLayout(dialog); layout.setContentsMargins(18,16,18,14); layout.setSpacing(10)
        intro=QLabel(words['intro']); intro.setWordWrap(True); intro.setStyleSheet('background:#fff3d6;color:#563d12;border:1px solid #e8c878;border-radius:7px;padding:11px;font-weight:650;')
        layout.addWidget(intro)
        scroll=QScrollArea(); scroll.setWidgetResizable(True); scroll.setStyleSheet('background:transparent;border:0')
        host=QWidget(); steps_layout=QVBoxLayout(host); steps_layout.setContentsMargins(2,3,6,3); steps_layout.setSpacing(8)
        for number,(heading_text,detail_text) in enumerate(words['steps'],1):
            card=QFrame(); card.setObjectName('materialCard')
            row=QHBoxLayout(card); row.setContentsMargins(12,10,12,10); row.setSpacing(12)
            badge=QLabel(f'{number:02d}'); badge.setAlignment(Qt.AlignmentFlag.AlignCenter); badge.setFixedSize(42,42); badge.setStyleSheet('background:#0b3970;color:white;border-radius:21px;font-size:16px;font-weight:800;')
            row.addWidget(badge,0,Qt.AlignmentFlag.AlignTop)
            text_col=QVBoxLayout(); text_col.setSpacing(4)
            heading=QLabel(heading_text); heading.setObjectName('materialName'); text_col.addWidget(heading)
            detail=QLabel(detail_text); detail.setObjectName('materialSpec'); detail.setWordWrap(True); text_col.addWidget(detail)
            row.addLayout(text_col,1); steps_layout.addWidget(card)
        steps_layout.addStretch(1); scroll.setWidget(host); layout.addWidget(scroll,1)
        link_button=QPushButton(words['standard']); link_button.clicked.connect(lambda:QDesktopServices.openUrl(QUrl('https://www.cpsc.gov/Business--Manufacturing/Business-Education/Business-Guidance/Bunk-Beds')))
        layout.addWidget(link_button)
        note=QLabel(words['amazon']); note.setWordWrap(True); note.setStyleSheet('color:#596b80;font-size:11px'); layout.addWidget(note)
        dialog.setLayoutDirection(Qt.RightToLeft if self.language=='ar' else Qt.LeftToRight)
        return dialog
    def _show_build_dialog(self):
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
        self.language_btn.setText(self.t('language')); self.language_btn.setMenu(lm)
        self.print_btn.setText(self.t('print')); self.print_btn.setMenu(pm)
        self.material_btn.setText(MATERIAL_TEXT[self.language]['button'])
        self.build_btn.setText(BUILD_TEXT[self.language]['button'])
        self._relabel()
    def _relabel(self):
        self.library_dialog.setWindowTitle(self.t('library')); self.add_btn.setText(self.t('add')); self.scan_btn.setText(self.t('scan')); self.dim_group.setTitle(self.t('dimensions')); self.move_group.setTitle(self.t('movement')); self.controls_dialog.setWindowTitle(self.t('movement')); self.dim_dialog.setWindowTitle(self.t('dimensions')); self.view_dim_title.setText(self.t('dimensions')); self.status_label.setText(self.t('warning'))
        self.library_btn.setToolTip(self.t('library')); self.controls_btn.setToolTip(self.t('movement')); self.dimensions_btn.setToolTip(self.t('dimensions'))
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
        self._populate_library()
        self._populate_model_menu()
        if self.rows and self.active is None: self.lib.setCurrentRow(0)
    def _localized_name(self,row):
        try:
            c=sqlite3.connect('file:'+row.db.resolve().as_posix()+'?mode=ro',uri=True)
            result=c.execute('SELECT name FROM model_text WHERE model_id=? AND lang=?',(row.ident,self.language)).fetchone(); c.close()
            if result and result[0]: return result[0]
        except Exception: pass
        return row.name
    def _populate_library(self):
        selected=next((i for i,r in enumerate(self.rows) if r==self.active),-1)
        self.lib.blockSignals(True); self.lib.clear()
        for r in self.rows:
            item=QListWidgetItem(f'{self._localized_name(r)}\n{r.db.name}'); item.setToolTip(f'Load {self._localized_name(r)}'); self.lib.addItem(item)
        if selected>=0: self.lib.setCurrentRow(selected)
        self.lib.blockSignals(False)
    def _populate_model_menu(self):
        if not hasattr(self,'model_cards_layout'): return
        while self.model_cards_layout.count():
            item=self.model_cards_layout.takeAt(0); widget=item.widget()
            if widget: widget.deleteLater()
        self.model_cards=[]
        for index,row in enumerate(self.rows):
            card=QToolButton(); card.setObjectName('modelCard'); card.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon); card.setIconSize(QSize(150,78)); card.setFixedSize(176,112); card.setText(self._localized_name(row)); card.setToolTip(self._localized_name(row)); card.setCheckable(True); card.setChecked(row==self.active)
            if row.thumbnail and row.thumbnail.is_file(): card.setIcon(QIcon(QPixmap(str(row.thumbnail))))
            card.clicked.connect(lambda checked=False,i=index:self._select_menu_model(i)); self.model_cards_layout.addWidget(card); self.model_cards.append(card)
        self.model_cards_layout.addStretch(1)
        self.model_cards_scroll.setVisible(bool(self.rows))
    def _select_menu_model(self,index):
        if index<0 or index>=len(self.rows): return
        self.select_model(index)
        self.lib.blockSignals(True)
        self.lib.setCurrentRow(index)
        self.lib.blockSignals(False)
        self._sync_model_menu()
    def _sync_model_menu(self):
        for i,card in enumerate(getattr(self,'model_cards',[])): card.setChecked(i<len(self.rows) and self.rows[i]==self.active)
    def add_databases(self):
        files,_=QFileDialog.getOpenFileNames(self,self.t('add'),str(self.root),'SQLite (*.db *.sqlite *.sqlite3)')
        if files: self.roots.extend(Path(x) for x in files); self.scan()
    def scan_folder(self):
        folder=QFileDialog.getExistingDirectory(self,self.t('scan'),str(self.root))
        if folder: self.roots.append(Path(folder)); self.scan()
    def select_model(self,index):
        if index<0 or index>=len(self.rows): return
        self.active=self.rows[index]
        self.model_title.setText(self._localized_name(self.active))
        self._sync_model_menu()
        self.timer.stop(); self.animations.clear(); pb.resetSimulation(physicsClientId=self.client); self.body=None; self.joints=[]; self.link_indices={}; self.pick_joint_by_link={}; self.controls=[]
        if not self.active.urdf.exists(): QMessageBox.warning(self,'Model unavailable',str(self.active.urdf)); return
        try:
            self.body=pb.loadURDF(str(self.active.urdf),useFixedBase=True,flags=pb.URDF_USE_SELF_COLLISION,physicsClientId=self.client)
            for i in range(pb.getNumJoints(self.body,physicsClientId=self.client)):
                info=pb.getJointInfo(self.body,i,physicsClientId=self.client)
                self.link_indices[info[12].decode()]=i
                if info[2] in (pb.JOINT_PRISMATIC,pb.JOINT_REVOLUTE): self.joints.append((i,info[1].decode(),float(info[8]),float(info[9])))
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
            self._fit_camera()
            self._joint_widgets(); self._dimension_widgets(); self.render()
        except Exception as e:
            print(f'Model load error: {e}',file=sys.stderr)
            QMessageBox.critical(self,'Load error',str(e))
    def _joint_widgets(self):
        while self.move_layout.count():
            item=self.move_layout.takeAt(0); w=item.widget(); w and w.deleteLater()
        self.controls=[]
        for idx,name,lo,hi in self.joints:
            label,minimum,maximum=self._joint_text(name)
            row=QFrame(); row.setObjectName('jointRow'); form=QVBoxLayout(row); form.setContentsMargins(7,5,7,5); form.setSpacing(3)
            heading=QHBoxLayout(); title=QLabel(label); title.setObjectName('jointTitle'); heading.addWidget(title,1)
            current=pb.getJointState(self.body,idx,physicsClientId=self.client)[0]; val=QLabel(f'{current:.2f} m'); heading.addWidget(val); form.addLayout(heading)
            slider=QSlider(Qt.Horizontal); slider.setRange(0,1000); slider.setValue(0)
            if hi>lo:
                slider.blockSignals(True); slider.setValue(round((current-lo)/(hi-lo)*1000)); slider.blockSignals(False)
            slider.setToolTip(f'Adjust {label.lower()} position')
            slider.valueChanged.connect(lambda n,i=idx,a=lo,b=hi,v=val:self._joint_changed(i,a+(b-a)*n/1000,v))
            buttons=QHBoxLayout(); close=QPushButton(minimum); op=QPushButton(maximum); close.setToolTip(f'Move {label.lower()} to {minimum.lower()}'); op.setToolTip(f'Move {label.lower()} to {maximum.lower()}'); buttons.addWidget(close); buttons.addWidget(op)
            close.clicked.connect(lambda checked=False,s=slider:s.setValue(0)); op.clicked.connect(lambda checked=False,s=slider:s.setValue(1000))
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
            rows=c.execute('SELECT d.dimension_key,d.value_text,d.unit,d.status,COALESCE(t.label,d.dimension_key) FROM dimensions d LEFT JOIN dimension_text t ON t.model_id=d.model_id AND t.dimension_key=d.dimension_key AND t.lang=? WHERE d.model_id=? ORDER BY d.sort_order',(self.language,self.active.ident)).fetchall()
            notes=c.execute('SELECT text FROM model_notes WHERE model_id=? AND lang=? ORDER BY sort_order',(self.active.ident,self.language)).fetchall(); c.close()
            for key,value,unit,status,label in rows:
                for index,layout in enumerate(layouts):
                    status_color='#ffbd72' if index else '#a12622'
                    status_key=str(status).strip().lower()
                    status_label=STATUS_LABELS.get(self.language,{}).get(status_key,status)
                    status_line=f'<br><span style="color:{status_color}">{status_label}</span>' if status_key else ''
                    w=QLabel(f'<b>{label}</b><br>{value} {unit}{status_line}')
                    w.setWordWrap(True)
                    if index: w.setObjectName('dimensionValue')
                    layout.addWidget(w)
            for (note,) in notes:
                for index,layout in enumerate(layouts):
                    w=QLabel('? '+note); w.setWordWrap(True)
                    if index: w.setObjectName('dimensionValue')
                    layout.addWidget(w)
        except Exception:
            for layout in layouts: layout.addWidget(QLabel(self.t('missing')))
        for index,layout in enumerate(layouts):
            warn=QLabel(self.t('warning')); warn.setWordWrap(True)
            warn.setStyleSheet('color:#ffbd72;font-weight:bold' if index else 'color:#9b241b;font-weight:bold')
            layout.addWidget(warn)
    def _joint_changed(self,i,val,label):
        pb.resetJointState(self.body,i,val,physicsClientId=self.client); label.setText(f'{val:.2f} m'); self.render()
    def _toggle_axis_rotation(self, axis, checked):
        if checked:
            for other,button in self.axis_rotation_buttons.items():
                if other!=axis: button.setChecked(False)
            self.auto_rotation_axis=axis
            self._rotation_last_tick=time.monotonic()
            self.rotation_timer.start()
        elif self.auto_rotation_axis==axis:
            self.auto_rotation_axis=None
            self.rotation_timer.stop()
    def _auto_rotate(self):
        axis=self.auto_rotation_axis
        if axis not in self.axis_rotation_buttons or not self.axis_rotation_buttons[axis].isChecked():
            self.auto_rotation_axis=None; self.rotation_timer.stop(); return
        now=time.monotonic()
        elapsed=max(0.0,min(0.05,now-self._rotation_last_tick))
        self._rotation_last_tick=now
        step=24.0*elapsed
        if axis=='X': self.rotate(0,0,step)
        elif axis=='Y': self.rotate(0,step,0)
        elif axis=='Z': self.rotate(step,0,0)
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
        painter.end(); return QIcon(pixmap)
    def pan_view(self,dx,dy):
        self.target[0]+=dx; self.target[2]+=dy; self.render()
    def _camera(self):
        return pb.computeViewMatrixFromYawPitchRoll(self.target,self.camera_dist,self.camera_yaw,self.camera_pitch,self.camera_roll,2)
    def _fit_camera(self):
        if self.body is None: return
        bounds=[]
        for link in range(-1,pb.getNumJoints(self.body,physicsClientId=self.client)):
            try: bounds.append(pb.getAABB(self.body,link,physicsClientId=self.client))
            except Exception: pass
        if not bounds: return
        mins=[min(box[0][axis] for box in bounds) for axis in range(3)]
        maxs=[max(box[1][axis] for box in bounds) for axis in range(3)]
        self.target=[(mins[0]+maxs[0])/2,(mins[1]+maxs[1])/2,mins[2]+(maxs[2]-mins[2])*0.42]
        aspect=max(0.5,self.view.width()/max(1,self.view.height()))
        probe_w=320; probe_h=max(240,round(probe_w/aspect)); probe_aspect=probe_w/probe_h
        projection=pb.computeProjectionMatrixFOV(45,probe_aspect,0.05,30)
        self.camera_dist=12.0
        for distance in np.arange(2.0,12.01,0.1):
            view=pb.computeViewMatrixFromYawPitchRoll(self.target,float(distance),self.camera_yaw,self.camera_pitch,self.camera_roll,2)
            image=pb.getCameraImage(probe_w,probe_h,view,projection,renderer=pb.ER_TINY_RENDERER,flags=pb.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,physicsClientId=self.client)
            seg=np.asarray(image[4],dtype=np.int32).reshape((probe_h,probe_w))
            ys,xs=np.where(seg>=0)
            if not len(xs): continue
            mx=max(6,round(probe_w*0.035)); my=max(6,round(probe_h*0.035))
            if xs.min()>=mx and xs.max()<probe_w-mx and ys.min()>=my and ys.max()<probe_h-my:
                self.camera_dist=float(distance); break
    def render(self):
        if self.body is None:return
        w=max(480,self.view.width()); h=max(360,self.view.height()); proj=pb.computeProjectionMatrixFOV(45,w/h,0.05,20); view_matrix=self._camera()
        img=pb.getCameraImage(w,h,view_matrix,proj,renderer=pb.ER_TINY_RENDERER,flags=pb.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,physicsClientId=self.client)
        self.view.segmentation=np.asarray(img[4],dtype=np.int32).reshape((h,w)).copy()
        pixels=np.asarray(img[2],dtype=np.uint8).reshape((h,w,4)).copy()
        seg=np.asarray(img[4],dtype=np.int32).reshape((h,w))
        pixels[:,:,:3][seg<0]=np.array([250,250,248],dtype=np.uint8)
        q=QImage(pixels.tobytes(),w,h,QImage.Format_RGBA8888).copy()
        self.view.setPixmap(QPixmap.fromImage(q).scaled(self.view.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))
    def pick_component(self,x,y):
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
        joint=self.pick_joint_by_link.get(link)
        if joint:
            i,name,lo,hi=joint
            now=pb.getJointState(self.body,i,physicsClientId=self.client)[0]
            target=hi if abs(now-lo)<abs(now-hi) else lo
            self.animations[i]=(now,target,0)
            self.timer.start(14); self.statusBar().showMessage(self._joint_text(name)[0]); return
    def _animate(self):
        if not self.animations:self.timer.stop(); return
        done=[]
        for idx,(start,target,tick) in list(self.animations.items()):
            tick+=1; value=start+(target-start)*min(1,tick/25)
            pb.resetJointState(self.body,idx,value,physicsClientId=self.client)
            self.animations[idx]=(start,target,tick)
            for joint,slider in self.controls:
                if joint==idx:
                    meta=next((j for j in self.joints if j[0]==idx),None)
                    if meta and meta[3]>meta[2]:
                        slider.blockSignals(True); slider.setValue(round((value-meta[2])/(meta[3]-meta[2])*1000)); slider.blockSignals(False)
            if tick>=25: done.append(idx)
        for idx in done:self.animations.pop(idx,None)
        self.render()
    def resizeEvent(self,e): super().resizeEvent(e); self.render()
    def rotate(self,yaw,pitch,roll=0): self.camera_yaw=(self.camera_yaw+yaw)%360; self.camera_pitch=max(-89,min(89,self.camera_pitch+pitch)); self.camera_roll=(self.camera_roll+roll)%360; self.render()
    def zoom(self,f): self.camera_dist=max(2,min(12,self.camera_dist*f)); self.render()
    def preset(self,k):
        self.camera_pitch=-89 if k=='top' else 89 if k=='bottom' else -15
        # presets retain real camera/world orientation; geometry remains unmirrored
        self.camera_yaw={'front':0,'back':180,'left':90,'right':-90,'top':0,'bottom':0,'3d':45}.get(k,self.camera_yaw); self.render()
    def reset_model(self):
        self.camera_yaw=45; self.camera_pitch=-12; self.camera_roll=0
        self.rotation_timer.stop(); self.auto_rotation_axis=None; self._rotation_last_tick=0.0
        for button in self.axis_rotation_buttons.values(): button.setChecked(False)
        self.timer.stop(); self.animations.clear()
        joint_meta={idx:(name,lo,hi) for idx,name,lo,hi in self.joints}
        for idx,s in self.controls:
            name,lo,hi=joint_meta[idx]; home=self._joint_home(name,lo,hi)
            value=lo if home is None else home
            s.setValue(round((value-lo)/(hi-lo)*1000) if hi>lo else 0)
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
            if key not in ('current','all'): self.preset(key)
            self.render(); painter.setPen(Qt.black); painter.drawText(30,40,self._localized_name(self.active) if self.active else 'Furniture')
            title=self.t(key); painter.drawText(30,70,title)
            pix=self.view.pixmap()
            if pix: painter.drawPixmap(30,90,int(rect.width()*0.68),int(rect.height()*0.62),pix)
            y=int(rect.height()*0.70)
            painter.drawText(30,y,self.t('warning'))
            try:
                c=sqlite3.connect('file:'+self.active.db.resolve().as_posix()+'?mode=ro',uri=True)
                rs=c.execute('SELECT COALESCE(t.label,d.dimension_key)||\': \'||d.value_text||\' \'||d.unit||\' (\'||d.status||\')\' FROM dimensions d LEFT JOIN dimension_text t ON t.model_id=d.model_id AND t.dimension_key=d.dimension_key AND t.lang=? WHERE d.model_id=? ORDER BY d.sort_order',(self.language,self.active.ident)).fetchall(); c.close()
                for j,(line,) in enumerate(rs[:12]): painter.drawText(30,y+28+j*22,line)
            except Exception: pass
        painter.end()
        if saved and self.body is not None:
            self.camera_yaw,self.camera_pitch,self.camera_roll,self.camera_dist=saved[:4]
            for (i,_,_,_),val in zip(self.joints,saved[4]): pb.resetJointState(self.body,i,val,physicsClientId=self.client)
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
