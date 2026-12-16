# Etape 12 du TP 8 : workflow Orange construit et execute avec les vrais widgets d'Orange.
# A lancer avec le Python d'Orange : %LOCALAPPDATA%\Programs\Orange\python.exe src\orange_etape12.py <chemin de tp-mlops>
import os, sys, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"; os.environ["QT_QPA_FONTDIR"] = "C:/Windows/Fonts"
ROOT = sys.argv[1]
from AnyQt.QtWidgets import QApplication, QComboBox
from AnyQt.QtCore import QPointF
app = QApplication(sys.argv)
from orangecanvas.registry import WidgetRegistry
from orangewidget.workflow.discovery import WidgetDiscovery
from orangewidget.workflow.widgetsscheme import WidgetsScheme
from orangecanvas.scheme import SchemeNode, SchemeLink
from Orange.canvas.config import Config
from Orange.data import DiscreteVariable
from Orange.widgets.utils.filedialogs import RecentPath
from Orange.widgets.utils.domaineditor import Column, Place

reg = WidgetRegistry(); WidgetDiscovery(reg).run(Config.widgets_entry_points())
D = {d.name: d for d in reg.widgets()}
sch = WidgetsScheme()
from orangecanvas.scheme.widgetmanager import WidgetManager
sch.widget_manager.set_creation_policy(WidgetManager.Immediate)
def spin(sec):
    t = time.time()
    while time.time() - t < sec:
        app.processEvents(); time.sleep(0.02)
def node(name, title, x, y, props=None):
    n = SchemeNode(D[name], title=title, position=(x, y), properties=props or {})
    sch.add_node(n); return n
def link(a, out, b, inp):
    sch.add_link(SchemeLink(a, out, b, inp))

f1 = node("File", "File", 80, 180)
smp = node("Data Sampler", "Data Sampler", 260, 180,
           {"sampling_type": 0, "sampleSizePercentage": 75, "use_seed": True, "stratify": True})
rf = node("Random Forest", "Random Forest", 440, 60, {"n_estimators": 100, "use_random_state": True})
fi = node("Feature Importance", "Feature Importance", 680, 40)
em = node("Explain Model", "Explain Model", 680, 160)
ice = node("ICE", "ICE", 680, 280)
f2 = node("File", "File (Mme Benali)", 440, 400)
ep = node("Explain Prediction", "Explain Prediction", 680, 400)

# File 1 : transactions.csv, fraude categorielle et cible
w1 = sch.widget_for_node(f1)
w1.recent_paths.insert(0, RecentPath.create(os.path.join(ROOT, "data", "transactions.csv"), []))
w1.source = w1.LOCAL_FILE; w1.load_data(); spin(1)
m = w1.domain_editor.model()
for row in m.variables:
    if row[Column.name] == "fraude":
        row[Column.tpe] = DiscreteVariable; row[Column.place] = Place.class_var
print("domaine avant :", [(r[0], r[1].__name__, r[2]) for r in m.variables])
w1.apply_domain_edit(); spin(1)
pass
w2 = sch.widget_for_node(f2)
w2.recent_paths.insert(0, RecentPath.create(os.path.join(ROOT, "data", "benali.csv"), []))
w2.source = w2.LOCAL_FILE; w2.load_data(); spin(1)
print("Mme Benali :", w2.data.domain, list(w2.data[0]))

link(f1, "Data", smp, "Data")
link(smp, "Data Sample", rf, "Data")
for n in (fi, em, ice):
    link(rf, "Model", n, "Model"); link(smp, "Remaining Data", n, "Data")
link(rf, "Model", ep, "Model"); link(smp, "Data Sample", ep, "Background Data"); link(f2, "Data", ep, "Data")
spin(40)

def set_target(w):
    for _ in range(300):
        for c in w.findChildren(QComboBox):
            if [c.itemText(i) for i in range(c.count())] == ["0", "1"]:
                if w.target_index != 1:
                    c.setCurrentIndex(1); c.activated[int].emit(1)
        spin(0.2)
        if w.target_index == 1:
            return 1
    return w.target_index
for n in (em, ice, ep):
    print(n.title, "cible :", set_target(sch.widget_for_node(n)))
wi = sch.widget_for_node(ice); print("ICE variable avant :", wi.feature)
if wi.feature is None or wi.feature.name != "montant":
    wi.feature = wi.data.domain["montant"]; wi._OWICE__on_feature_changed()
print("ICE variable :", wi.feature)
spin(60)
for n in (em, ice, ep): print("verif", n.title, sch.widget_for_node(n).target_index)

ws = sch.widget_for_node(smp); print("Sample :", ws.sampled_instances, ws.sampleSizePercentage, ws.use_seed, ws.stratify)
wr = sch.widget_for_node(rf); print("RF :", wr.n_estimators, wr.use_random_state)
wep = sch.widget_for_node(ep)
r = wep._OWExplainPrediction__results
print("ExplainPrediction target_index :", wep.target_index, "| domaine modele :", wep.model.domain, wep.model.domain.class_var.values)
print("RESULTS attrs :", [a for a in dir(r) if not a.startswith('_')])
os.makedirs(os.path.join(ROOT, "reports", "captures"), exist_ok=True)
import pickle; pickle.dump({"r": r}, open(os.path.join(os.environ["TEMP"], "orange12", "ep.pkl"), "wb"))
for n, fn in [(ep, "tp8_orange_explain_prediction"), (em, "tp8_orange_explain_model"),
              (ice, "tp8_orange_ice"), (fi, "tp8_orange_feature_importance")]:
    w = sch.widget_for_node(n); w.resize(1000, 650); w.show(); spin(2)
    w.grab().save(os.path.join(ROOT, "reports", "captures", fn + ".png"))
wfi = sch.widget_for_node(fi)
res = wfi.results; print("FI type :", type(res)); print("FI :", [(a, getattr(res, a)) for a in dir(res) if not a.startswith("_")][:6] if res is not None else None)
pickle.dump({"fi": res}, open(os.path.join(os.environ["TEMP"], "orange12", "fi.pkl"), "wb"))
sch.sync_node_properties()
from orangecanvas.scheme.readwrite import scheme_to_ows_stream
with open(os.path.join(ROOT, "workflows", "explication-tp8.ows"), "wb") as fh:
    scheme_to_ows_stream(sch, fh, pretty=True, pickle_fallback=True)
# capture du workflow
from orangecanvas.canvas.scene import CanvasScene
from AnyQt.QtGui import QImage, QPainter, QColor
sc = CanvasScene(); sc.set_registry(reg); sc.set_scheme(sch); spin(1)
rect = sc.itemsBoundingRect().adjusted(-30, -30, 30, 30)
img = QImage(int(rect.width()) * 2, int(rect.height()) * 2, QImage.Format_ARGB32); img.fill(QColor("white"))
p = QPainter(img); p.setRenderHint(QPainter.Antialiasing); sc.render(p, source=rect); p.end()
img.save(os.path.join(ROOT, "reports", "captures", "tp8_orange_workflow.png"))
print("FIN")
