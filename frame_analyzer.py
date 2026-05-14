import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import math
import json
import csv
import copy
import time

# ═══════════════════════════════════════════════════════
# PALETTE
# ═══════════════════════════════════════════════════════
C = {
    "bg":     "#F5F0E8",
    "bg2":    "#EDE8DE",
    "bg3":    "#E2DBD0",
    "card":   "#FAFAF7",
    "border": "#D4CCC0",
    "border2":"#C4BAB0",
    "text":   "#2C2420",
    "text2":  "#6B5F58",
    "text3":  "#9E948C",
    "accent": "#C0522A",
    "accent2":"#A8441F",
    "green":  "#4A7C59",
    "red":    "#C0392B",
    "amber":  "#B07A2A",
    "purple": "#6B5B9E",
    "blue":   "#3D6B8E",
    "mono":   "Courier New",
    "sans":   "Segoe UI",
}

def blend(hex_col, alpha, bg="#F5F0E8"):
    if isinstance(alpha, str): alpha = int(alpha, 16)
    a = alpha / 255.0
    r = int(hex_col[1:3], 16); g = int(hex_col[3:5], 16); b = int(hex_col[5:7], 16)
    br = int(bg[1:3], 16);     bg_ = int(bg[3:5], 16);    bb = int(bg[5:7], 16)
    return f"#{int(r*a+br*(1-a)):02x}{int(g*a+bg_*(1-a)):02x}{int(b*a+bb*(1-a)):02x}"

# ═══════════════════════════════════════════════════════
# CORE MATH — Direct Stiffness Method
# ═══════════════════════════════════════════════════════

def member_geometry(n1, n2):
    dx = n2["x"] - n1["x"]; dy = n2["y"] - n1["y"]
    L = math.hypot(dx, dy)
    if L < 1e-12: raise ValueError("Zero-length member!")
    angle = math.atan2(dy, dx)
    return L, angle, math.cos(angle), math.sin(angle)

def local_stiffness(E, A, I, L):
    ea = E*A/L; ei3 = E*I/L**3; ei2 = E*I/L**2; ei1 = E*I/L
    k = [[0.]*6 for _ in range(6)]
    k[0][0]=ea; k[0][3]=-ea; k[3][0]=-ea; k[3][3]=ea
    k[1][1]=12*ei3; k[1][2]=6*ei2;  k[1][4]=-12*ei3; k[1][5]=6*ei2
    k[2][1]=6*ei2;  k[2][2]=4*ei1;  k[2][4]=-6*ei2;  k[2][5]=2*ei1
    k[4][1]=-12*ei3;k[4][2]=-6*ei2; k[4][4]=12*ei3;  k[4][5]=-6*ei2
    k[5][1]=6*ei2;  k[5][2]=2*ei1;  k[5][4]=-6*ei2;  k[5][5]=4*ei1
    return k

def transform(c, s):
    T=[[0.]*6 for _ in range(6)]
    T[0][0]=c; T[0][1]=s; T[1][0]=-s; T[1][1]=c; T[2][2]=1.
    T[3][3]=c; T[3][4]=s; T[4][3]=-s; T[4][4]=c; T[5][5]=1.
    return T

def mmul(A,B):
    m,k,n=len(A),len(B),len(B[0])
    return [[sum(A[i][p]*B[p][j] for p in range(k)) for j in range(n)] for i in range(m)]

def mT(M): return [[M[r][c] for r in range(len(M))] for c in range(len(M[0]))]

def mv(M,v): return [sum(M[i][j]*v[j] for j in range(len(v))) for i in range(len(M))]

def global_stiffness(E, A, I, c, s, L):
    kl=local_stiffness(E,A,I,L); T=transform(c,s); Tt=mT(T)
    return mmul(Tt, mmul(kl, T))

def fef_local(L, udl, uvl_s, uvl_e, pls):
    f=[0.]*6
    if udl:
        f[1]+=udl*L/2; f[2]+=udl*L*L/12; f[4]+=udl*L/2; f[5]-=udl*L*L/12
    w1,w2=uvl_s,uvl_e
    if w1 or w2:
        if w1: f[1]+=w1*L/2; f[2]+=w1*L*L/12; f[4]+=w1*L/2; f[5]-=w1*L*L/12
        dw=w2-w1
        if dw: f[1]+=3*dw*L/20; f[2]+=dw*L*L/30; f[4]+=7*dw*L/20; f[5]-=dw*L*L/20
    for pl in pls:
        a=pl["pos"]; P=pl["load"]; b=L-a
        if a<0 or b<0: continue
        f[1]+=P*b*b*(3*a+b)/L**3; f[2]+=P*a*b*b/L**2
        f[4]+=P*a*a*(a+3*b)/L**3; f[5]-=P*a*a*b/L**2
    return f

def node_dofs(nid): return [(nid-1)*3, (nid-1)*3+1, (nid-1)*3+2]

def gauss(A, b):
    max_val = max((abs(x) for row in A for x in row), default=1.0)
    tol = max(1e-14, max_val * 1e-11)
    n=len(b); aug=[A[i][:]+[b[i]] for i in range(n)]
    for col in range(n):
        mv_=abs(aug[col][col]); pr=col
        for row in range(col+1,n):
            if abs(aug[row][col])>mv_: mv_=abs(aug[row][col]); pr=row
        if mv_<tol: raise ValueError("Singular matrix — check boundary conditions!")
        aug[col],aug[pr]=aug[pr],aug[col]
        for row in range(n):
            if row==col: continue
            f=aug[row][col]/aug[col][col]
            for j in range(col,n+1): aug[row][j]-=f*aug[col][j]
    return [aug[i][n]/aug[i][i] for i in range(n)]

def solve(nodes, members):
    if len(nodes)<2 or not members: raise ValueError("Need ≥2 nodes and ≥1 member.")
    nd=len(nodes)*3
    K=[[0.]*nd for _ in range(nd)]
    F=[0.]*nd
    nmap={n["id"]:n for n in nodes}

    for m in members:
        n1,n2=nmap[m["node1"]],nmap[m["node2"]]
        L,ang,c,s=member_geometry(n1,n2)
        Ke=global_stiffness(m["E"],m["A"],m["I"],c,s,L)
        ds=node_dofs(m["node1"])+node_dofs(m["node2"])
        for i in range(6):
            for j in range(6): K[ds[i]][ds[j]]+=Ke[i][j]

    for node in nodes:
        ds=node_dofs(node["id"])
        F[ds[0]]+=node.get("Fx",0); F[ds[1]]+=node.get("Fy",0); F[ds[2]]+=node.get("M",0)

    for m in members:
        n1,n2=nmap[m["node1"]],nmap[m["node2"]]
        L,ang,c,s=member_geometry(n1,n2)
        fefl=fef_local(L,m.get("udl",0),m.get("uvl_start",0),m.get("uvl_end",0),m.get("point_loads",[]))
        T=transform(c,s); Tt=mT(T)
        fefg=mv(Tt,fefl)
        ds=node_dofs(m["node1"])+node_dofs(m["node2"])
        for i in range(6): F[ds[i]]-=fefg[i]

    free=[]; fixed=[]; presc={}
    for node in nodes:
        ds=node_dofs(node["id"])
        bcs=[node.get("bc_u",0),node.get("bc_v",0),node.get("bc_theta",0)]
        sett=[node.get("dx",0),node.get("dy",0),node.get("dtheta",0)]
        for i in range(3):
            if bcs[i]: fixed.append(ds[i]); presc[ds[i]]=sett[i]
            else: free.append(ds[i])
    free.sort(); fixed.sort()

    Kaa=[[K[r][c] for c in free] for r in free]
    Kar=[[K[r][c] for c in fixed] for r in free]
    Fa=[F[i] for i in free]
    dr=[presc.get(i,0) for i in fixed]
    KarDr=mv(Kar,dr) if fixed else [0.]*len(free)
    Fa_mod=[Fa[i]-KarDr[i] for i in range(len(free))]
    da=gauss(Kaa,Fa_mod)

    d=[0.]*nd
    for i,dof in enumerate(free): d[dof]=da[i]
    for dof in fixed: d[dof]=presc.get(dof,0)

    Kd=mv(K,d); R=[Kd[i]-F[i] for i in range(nd)]

    nodal_disp=[]
    for node in nodes:
        ds=node_dofs(node["id"])
        nodal_disp.append({"node":node["id"],"u":d[ds[0]],"v":d[ds[1]],"theta":d[ds[2]]})

    reactions=[]
    for node in nodes:
        ds=node_dofs(node["id"])
        bcs=[node.get("bc_u",0),node.get("bc_v",0),node.get("bc_theta",0)]
        if any(bcs):
            reactions.append({"node":node["id"],
                               "Rx":R[ds[0]] if bcs[0] else 0,
                               "Ry":R[ds[1]] if bcs[1] else 0,
                               "M" :R[ds[2]] if bcs[2] else 0})

    member_forces=[]
    for m in members:
        n1,n2=nmap[m["node1"]],nmap[m["node2"]]
        L,ang,c,s=member_geometry(n1,n2)
        ds=node_dofs(m["node1"])+node_dofs(m["node2"])
        dg=[d[i] for i in ds]
        T=transform(c,s); dl=mv(T,dg)
        kl=local_stiffness(m["E"],m["A"],m["I"],L)
        fefl=fef_local(L,m.get("udl",0),m.get("uvl_start",0),m.get("uvl_end",0),m.get("point_loads",[]))
        Kdl=mv(kl,dl); fl=[Kdl[i]+fefl[i] for i in range(6)]
        member_forces.append({"member":m["id"],"node1":m["node1"],"node2":m["node2"],
                               "L":L,"angle_deg":math.degrees(ang),
                               "FA1":fl[0],"FV1":fl[1],"M1":fl[2],
                               "FA2":fl[3],"FV2":fl[4],"M2":fl[5]})

    return {"nodal_disp":nodal_disp,"reactions":reactions,
            "member_forces":member_forces,"d":d,"R":R}


# ═══════════════════════════════════════════════════════
# GUI
# ═══════════════════════════════════════════════════════

_E, _A, _I = 2e8, 0.045, 8.333e-4

def default_node(nid, x=0, y=0):
    return {"id":nid,"x":x,"y":y,"bc_u":0,"bc_v":0,"bc_theta":0,
            "Fx":0,"Fy":0,"M":0,"dx":0,"dy":0,"dtheta":0}

def default_member(mid, n1, n2):
    return {"id":mid,"node1":n1,"node2":n2,"E":_E,"A":_A,"I":_I,
            "udl":0,"uvl_start":0,"uvl_end":0,"point_loads":[]}


class FrameApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CIL3060 — Plane Frame Analyzer  (Direct Stiffness Method)")
        self.geometry("1400x860")
        self.minsize(1000, 600)
        self.configure(bg=C["bg"])

        self.nodes   = []
        self.members = []
        self.results = None
        self._history = []
        self._hidx   = -1

        # Canvas state
        self._cam_x = 350.0
        self._cam_y = 450.0
        self._cam_s = 50.0   # pixels per unit
        self._pan   = False
        self._lmx = self._lmy = 0
        self._hx = self._hy = 0          # hover pixel coords
        self._hwx = self._hwy_w = 0       # hover world coords

        # Interaction modes
        self.mode   = "select"   # select | add_node | add_member
        self._mem_start = None   # first node in draw-member mode
        self._drag_node = None
        self._sel_node  = None
        self._sel_mem   = None
        self._hover_node = None
        self._hover_mem  = None

        # View flags
        self.snap_size   = tk.DoubleVar(value=0.5)
        self.show_grid   = tk.BooleanVar(value=True)
        self.show_labels = tk.BooleanVar(value=True)
        self.show_loads  = tk.BooleanVar(value=True)
        self.show_rxns   = tk.BooleanVar(value=True)
        self.show_deform = tk.BooleanVar(value=True)
        self.show_bmd    = tk.BooleanVar(value=False)
        self.show_sfd    = tk.BooleanVar(value=False)
        self.bmd_scale   = tk.DoubleVar(value=0.05)
        self._dirty      = True   # canvas needs redraw
        self._hud_after  = None   # pending HUD update id

        self._style()
        self._build_ui()
        self._save_state()
        self._schedule_redraw()
        self._hud_loop()

    # ─── ttk style ──────────────────────────────────────────────────────────
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        base_opts = {"background":C["bg"],"foreground":C["text"],"font":(C["sans"],9)}
        s.configure("TFrame", background=C["bg"])
        s.configure("P.TFrame", background=C["bg2"])
        s.configure("Card.TFrame", background=C["card"])
        s.configure("TLabel", **base_opts)
        s.configure("H.TLabel", background=C["bg2"], foreground=C["text"], font=(C["sans"],9,"bold"))
        s.configure("S.TLabel", background=C["bg2"], foreground=C["text2"], font=(C["sans"],8))
        s.configure("TButton", background=C["bg3"], foreground=C["text"],
                    font=(C["sans"],9), relief="flat", padding=(8,4))
        s.map("TButton", background=[("active",C["border2"])])
        s.configure("Accent.TButton", background=C["accent"], foreground="white",
                    font=(C["sans"],9,"bold"), padding=(12,5))
        s.map("Accent.TButton", background=[("active",C["accent2"])])
        s.configure("Tool.TButton", background=C["bg3"], foreground=C["text2"],
                    font=(C["sans"],8), relief="flat", padding=(5,3))
        s.map("Tool.TButton", background=[("active",C["border"])])
        s.configure("Active.TButton", background=C["accent"], foreground="white",
                    font=(C["sans"],8,"bold"), padding=(5,3))
        s.configure("TNotebook", background=C["bg2"], borderwidth=0)
        s.configure("TNotebook.Tab", background=C["bg3"], foreground=C["text2"],
                    font=(C["sans"],9), padding=(10,5))
        s.map("TNotebook.Tab",
              background=[("selected",C["card"])],
              foreground=[("selected",C["accent"])])
        s.configure("Treeview", background=C["card"], foreground=C["text"],
                    fieldbackground=C["card"], rowheight=20, font=(C["mono"],8))
        s.configure("Treeview.Heading", background=C["bg2"], foreground=C["text2"],
                    font=(C["sans"],8,"bold"))
        s.map("Treeview", background=[("selected",blend(C["accent"],"44"))],
              foreground=[("selected",C["accent"])])
        s.configure("TCheckbutton", background=C["bg2"], foreground=C["text2"],
                    font=(C["sans"],8))
        s.configure("TScale", background=C["bg2"])

    # ─── Layout ─────────────────────────────────────────────────────────────
    def _build_ui(self):
        # Top toolbar
        tb = tk.Frame(self, bg=C["bg2"], height=46)
        tb.pack(fill="x", side="top")
        tb.pack_propagate(False)
        self._build_toolbar(tb)

        # Paned: sidebar | canvas
        paned = tk.PanedWindow(self, orient=tk.HORIZONTAL, bg=C["border"],
                               sashwidth=4, sashrelief="flat")
        paned.pack(fill="both", expand=True)

        # Left sidebar
        sidebar = tk.Frame(paned, bg=C["bg2"], width=360)
        sidebar.pack_propagate(False)
        paned.add(sidebar, minsize=280)
        self._build_sidebar(sidebar)

        # Right: canvas + status
        right = tk.Frame(paned, bg=C["bg"])
        paned.add(right, minsize=500)

        self._build_canvas(right)

        # Status bar
        sb = tk.Frame(right, bg=C["bg2"], height=22)
        sb.pack(fill="x", side="bottom")
        sb.pack_propagate(False)
        self._status_var = tk.StringVar(value="Ready — Shift+Click to add node, M to draw member, drag to move")
        self._status_lbl = tk.Label(sb, textvariable=self._status_var,
                                    bg=C["bg2"], fg=C["text3"], font=(C["mono"],8),
                                    anchor="w", padx=8)
        self._status_lbl.pack(fill="both")
        self.set_mode("select")

    # ─── Toolbar ────────────────────────────────────────────────────────────
    def _build_toolbar(self, tb):
        # Title
        tk.Label(tb, text="CIL3060", bg=C["bg2"], fg=C["text"],
                 font=(C["sans"],13,"bold")).pack(side="left", padx=(14,2), pady=8)
        tk.Label(tb, text="Frame Analyzer", bg=C["bg2"], fg=C["accent"],
                 font=(C["sans"],13,"bold")).pack(side="left", pady=8)

        tk.Frame(tb, bg=C["border"], width=1).pack(side="left", fill="y", padx=10, pady=6)

        # Mode buttons
        self._mode_btns = {}
        modes = [("↖ Select","select"), ("⊕ Node","add_node"), ("╱ Member","add_member")]
        for label, mode in modes:
            b = tk.Button(tb, text=label, bg=C["bg3"], fg=C["text2"],
                          font=(C["sans"],8,"bold"), relief="flat", padx=8, pady=4,
                          cursor="hand2", command=lambda m=mode: self.set_mode(m))
            b.pack(side="left", padx=2, pady=8)
            self._mode_btns[mode] = b

        tk.Frame(tb, bg=C["border"], width=1).pack(side="left", fill="y", padx=10, pady=6)

        # Action buttons
        for text, cmd in [("🗑 Clear", self._clear_all),
                          ("⤢ Fit View", self._fit_view),
                          ("💾 Save", self._save_json),
                          ("📂 Load", self._load_file),
                          ("⬇ Export CSV", self._export_csv)]:
            tk.Button(tb, text=text, bg=C["bg3"], fg=C["text2"],
                      font=(C["sans"],8), relief="flat", padx=6, pady=4,
                      cursor="hand2", command=cmd).pack(side="left", padx=2, pady=8)

        tk.Frame(tb, bg=C["border"], width=1).pack(side="left", fill="y", padx=10, pady=6)

        tk.Button(tb, text="▶  Analyse", bg=C["accent"], fg="white",
                  font=(C["sans"],10,"bold"), relief="flat", padx=14, pady=4,
                  cursor="hand2", command=self._run_analysis).pack(side="left", padx=4, pady=6)

        # Undo/Redo on right
        for text, cmd in [("↩", self._undo), ("↪", self._redo)]:
            tk.Button(tb, text=text, bg=C["bg3"], fg=C["text2"],
                      cursor="hand2", command=cmd).pack(side="right", padx=2, pady=8)

    def set_mode(self, mode):
        self.mode = mode
        self._mem_start = None
        for m, b in self._mode_btns.items():
            if m == mode:
                b.config(bg=C["accent"], fg="white")
            else:
                b.config(bg=C["bg3"], fg=C["text2"])
        cursors = {"select":"arrow","add_node":"crosshair","add_member":"pencil"}
        if hasattr(self, 'canvas'):
            self.canvas.config(cursor=cursors.get(mode,"arrow"))
        hints = {"select":"Drag nodes to move • Click node/member for properties • Drag empty area to pan",
                 "add_node":"Click on canvas to place node • Shift+Click also works",
                 "add_member":"Click node 1 then node 2 to draw member • Esc to cancel"}
        self._set_status(hints.get(mode,""))
        self._mark_dirty()

    # ─── Sidebar ────────────────────────────────────────────────────────────
    def _build_sidebar(self, parent):
        self.nb = ttk.Notebook(parent)
        self.nb.pack(fill="both", expand=True, padx=4, pady=4)

        # Tab 1: Nodes
        self.tab_nodes = ttk.Frame(self.nb, style="Card.TFrame")
        self.nb.add(self.tab_nodes, text="  Nodes  ")
        self._build_nodes_tab(self.tab_nodes)

        # Tab 2: Members
        self.tab_mems = ttk.Frame(self.nb, style="Card.TFrame")
        self.nb.add(self.tab_mems, text="  Members  ")
        self._build_members_tab(self.tab_mems)

        # Tab 3: Results
        self.tab_results = ttk.Frame(self.nb, style="Card.TFrame")
        self.nb.add(self.tab_results, text="  Results  ")
        self._build_results_tab(self.tab_results)

        # Tab 4: View
        self.tab_view = ttk.Frame(self.nb, style="Card.TFrame")
        self.nb.add(self.tab_view, text="  View  ")
        self._build_view_tab(self.tab_view)

        # Global defaults at bottom
        bot = tk.Frame(parent, bg=C["bg3"])
        bot.pack(fill="x", padx=4, pady=(0,4))
        tk.Label(bot, text="Default E/A/I  (applied to new members)", bg=C["bg3"],
                 fg=C["text2"], font=(C["sans"],8)).pack(anchor="w", padx=6, pady=(4,0))
        row = tk.Frame(bot, bg=C["bg3"])
        row.pack(fill="x", padx=6, pady=4)
        self._def_E = self._lentry(row, "E (kPa)", "200000000", 12)
        self._def_A = self._lentry(row, "A (m²)",  "0.045",     10)
        self._def_I = self._lentry(row, "I (m⁴)",  "8.333e-4",  10)
        tk.Button(bot, text="Apply to ALL members", bg=C["accent"], fg="white",
                  font=(C["sans"],8), relief="flat", padx=6, pady=3,
                  cursor="hand2", command=self._apply_all).pack(anchor="w", padx=6, pady=(0,6))

    def _lentry(self, parent, lbl, default, w=10):
        f = tk.Frame(parent, bg=C["bg3"])
        f.pack(side="left", padx=(0,8))
        tk.Label(f, text=lbl, bg=C["bg3"], fg=C["text3"],
                 font=(C["mono"],7)).pack(anchor="w")
        e = tk.Entry(f, width=w, bg=C["card"], fg=C["text"],
                     font=(C["mono"],8), relief="flat",
                     highlightbackground=C["border"], highlightthickness=1)
        e.insert(0, default)
        e.pack()
        return e

    # ─── Nodes Tab ──────────────────────────────────────────────────────────
    def _build_nodes_tab(self, parent):
        hdr = tk.Frame(parent, bg=C["bg3"])
        hdr.pack(fill="x")
        tk.Label(hdr, text="Nodes", bg=C["bg3"], fg=C["text"],
                 font=(C["sans"],9,"bold")).pack(side="left", padx=8, pady=6)
        tk.Button(hdr, text="+ Add Node", bg=C["accent"], fg="white",
                  font=(C["sans"],8,"bold"), relief="flat", padx=6, pady=2,
                  cursor="hand2", command=self._add_node_dialog).pack(side="right", padx=6, pady=4)

        # Column headers
        col_info = [("#",3),("x",6),("y",6),("bc_u",4),("bc_v",4),("bc_θ",4),
                    ("Fx",7),("Fy",7),("M",7),("",2)]
        self._col_w = [c[1] for c in col_info]
        hf = tk.Frame(parent, bg=C["bg3"])
        hf.pack(fill="x")
        for h,w in col_info:
            tk.Label(hf, text=h, bg=C["bg3"], fg=C["text3"],
                     font=(C["mono"],7), width=w, anchor="center", padx=1).pack(side="left")

        # Scrollable list
        sc = tk.Canvas(parent, bg=C["card"], bd=0, highlightthickness=0)
        vsb = ttk.Scrollbar(parent, orient="vertical", command=sc.yview)
        sc.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        sc.pack(fill="both", expand=True)
        self._node_list_canvas = sc
        self._node_list_inner = tk.Frame(sc, bg=C["card"])
        sc.create_window((0,0), window=self._node_list_inner, anchor="nw")
        self._node_list_inner.bind("<Configure>",
            lambda e: sc.configure(scrollregion=sc.bbox("all")))
        sc.bind("<MouseWheel>", lambda e: sc.yview_scroll(-1*int(e.delta/120),"units"))
        self._render_node_list()

    def _render_node_list(self):
        f = self._node_list_inner
        for w in f.winfo_children(): w.destroy()
        for i, node in enumerate(self.nodes):
            bg = C["card"] if i%2==0 else C["bg2"]
            rf = tk.Frame(f, bg=bg)
            rf.pack(fill="x")
            tk.Label(rf, text=str(node["id"]), bg=bg, fg=C["accent"],
                     font=(C["mono"],8,"bold"), width=3).pack(side="left", padx=1)
            fields = [("x",6),("y",6),("bc_u",4),("bc_v",4),("bc_theta",4),
                      ("Fx",7),("Fy",7),("M",7)]
            for key,w in fields:
                v = tk.StringVar(value=str(node.get(key,0)))
                e = tk.Entry(rf, textvariable=v, width=w, bg=bg, fg=C["text"],
                             font=(C["mono"],7), relief="flat", bd=0,
                             highlightbackground=C["border"], highlightthickness=0)
                e.pack(side="left", padx=1, pady=1)
                def cb(ev, n=node, k=key, var=v):
                    try:
                        val = float(var.get())
                        if k in ("bc_u","bc_v","bc_theta"): val = int(val)
                        n[k] = val; self._mark_dirty()
                    except: pass
                e.bind("<FocusOut>", cb)
                e.bind("<Return>", cb)
            tk.Button(rf, text="✕", bg=bg, fg=C["red"], font=(C["sans"],8),
                      relief="flat", padx=2, cursor="hand2",
                      command=lambda i=i: self._del_node(i)).pack(side="left")

    # ─── Members Tab ────────────────────────────────────────────────────────
    def _build_members_tab(self, parent):
        hdr = tk.Frame(parent, bg=C["bg3"])
        hdr.pack(fill="x")
        tk.Label(hdr, text="Members", bg=C["bg3"], fg=C["text"],
                 font=(C["sans"],9,"bold")).pack(side="left", padx=8, pady=6)
        tk.Button(hdr, text="+ Add Member", bg=C["accent"], fg="white",
                  font=(C["sans"],8,"bold"), relief="flat", padx=6, pady=2,
                  cursor="hand2", command=self._add_member_dialog).pack(side="right", padx=6, pady=4)

        hf = tk.Frame(parent, bg=C["bg3"])
        hf.pack(fill="x")
        for h,w in [("#",3),("N1",4),("N2",4),("E",9),("A",7),("I",9),
                    ("UDL",5),("UVLs",5),("UVLe",5),("",2)]:
            tk.Label(hf, text=h, bg=C["bg3"], fg=C["text3"],
                     font=(C["mono"],7), width=w, anchor="center", padx=1).pack(side="left")

        sc = tk.Canvas(parent, bg=C["card"], bd=0, highlightthickness=0)
        vsb = ttk.Scrollbar(parent, orient="vertical", command=sc.yview)
        sc.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        sc.pack(fill="both", expand=True)
        self._mem_list_canvas = sc
        self._mem_list_inner = tk.Frame(sc, bg=C["card"])
        sc.create_window((0,0), window=self._mem_list_inner, anchor="nw")
        self._mem_list_inner.bind("<Configure>",
            lambda e: sc.configure(scrollregion=sc.bbox("all")))
        sc.bind("<MouseWheel>", lambda e: sc.yview_scroll(-1*int(e.delta/120),"units"))
        self._render_mem_list()

    def _render_mem_list(self):
        f = self._mem_list_inner
        for w in f.winfo_children(): w.destroy()
        for i, m in enumerate(self.members):
            bg = C["card"] if i%2==0 else C["bg2"]
            rf = tk.Frame(f, bg=bg)
            rf.pack(fill="x")
            tk.Label(rf, text=str(m["id"]), bg=bg, fg=C["purple"],
                     font=(C["mono"],8,"bold"), width=3).pack(side="left", padx=1)
            fields = [("node1",4),("node2",4),("E",9),("A",7),("I",9),
                      ("udl",5),("uvl_start",5),("uvl_end",5)]
            for key,w in fields:
                v = tk.StringVar(value=str(m.get(key,0)))
                e = tk.Entry(rf, textvariable=v, width=w, bg=bg, fg=C["text"],
                             font=(C["mono"],7), relief="flat", bd=0,
                             highlightbackground=C["border"], highlightthickness=0)
                e.pack(side="left", padx=1, pady=1)
                def cb(ev, mb=m, k=key, var=v):
                    try:
                        val = float(var.get())
                        if k in ("node1","node2"): val = int(val)
                        mb[k] = val; self._mark_dirty()
                    except: pass
                e.bind("<FocusOut>", cb)
                e.bind("<Return>", cb)
            tk.Button(rf, text="✕", bg=bg, fg=C["red"], font=(C["sans"],8),
                      relief="flat", padx=2, cursor="hand2",
                      command=lambda i=i: self._del_member(i)).pack(side="left")

            # Point loads sub-row
            plf = tk.Frame(f, bg=blend(C["bg2"],"cc"))
            plf.pack(fill="x", padx=12, pady=1)
            tk.Label(plf, text=f"Point loads on M{m['id']}:", bg=plf["bg"],
                     fg=C["text3"], font=(C["mono"],7)).pack(side="left")
            for j, pl in enumerate(m.get("point_loads",[])):
                plr = tk.Frame(plf, bg=plf["bg"])
                plr.pack(side="left", padx=4)
                for lbl,pk in [("pos",6),("P",7)]:
                    tk.Label(plr, text=lbl+":", bg=plf["bg"], fg=C["text3"],
                             font=(C["mono"],7)).pack(side="left")
                    pv = tk.StringVar(value=str(pl[pk if pk!="P" else "load"]))
                    pe = tk.Entry(plr, textvariable=pv, width=6, bg=C["card"],
                                  fg=C["text"], font=(C["mono"],7), relief="flat")
                    pe.pack(side="left", padx=1)
                    real_key = "pos" if pk == "pos" else "load"
                    def plcb(ev, mi=i, ji=j, k=real_key, var=pv):
                        try: self.members[mi]["point_loads"][ji][k]=float(var.get()); self._mark_dirty()
                        except: pass
                    pe.bind("<FocusOut>", plcb); pe.bind("<Return>", plcb)
                tk.Button(plr, text="✕", bg=plf["bg"], fg=C["red"],
                          font=(C["sans"],7), relief="flat",
                          command=lambda mi=i,ji=j: self._del_pl(mi,ji)).pack(side="left")
            tk.Button(plf, text="+ Point Load", bg=plf["bg"], fg=C["blue"],
                      font=(C["mono"],7), relief="flat", cursor="hand2",
                      command=lambda mi=i: self._add_pl(mi)).pack(side="left", padx=4)

    # ─── Results Tab ────────────────────────────────────────────────────────
    def _build_results_tab(self, parent):
        self._res_nb = ttk.Notebook(parent)
        self._res_nb.pack(fill="both", expand=True)
        self._res_tabs = {}
        for name in ["Displacements","Reactions","Member Forces","BMD/SFD"]:
            t = ttk.Frame(self._res_nb, style="Card.TFrame")
            self._res_nb.add(t, text=f"  {name}  ")
            self._res_tabs[name] = t
            tk.Label(t, text="Run ▶ Analyse to see results.",
                     bg=C["card"], fg=C["text3"], font=(C["sans"],9)).pack(expand=True)

    # ─── View Tab ───────────────────────────────────────────────────────────
    def _build_view_tab(self, parent):
        f = tk.Frame(parent, bg=C["card"])
        f.pack(fill="both", expand=True, padx=6, pady=6)

        tk.Label(f, text="Display Options", bg=C["card"], fg=C["text"],
                 font=(C["sans"],10,"bold")).pack(anchor="w", pady=(4,8))

        checks = [("Grid", self.show_grid), ("Labels", self.show_labels),
                  ("Loads", self.show_loads), ("Reactions", self.show_rxns),
                  ("Deformed shape", self.show_deform),
                  ("Bending Moment Diagram", self.show_bmd),
                  ("Shear Force Diagram", self.show_sfd)]
        for text, var in checks:
            tk.Checkbutton(f, text=text, variable=var, bg=C["card"],
                           fg=C["text"], font=(C["sans"],9),
                           activebackground=C["card"],
                           command=self._mark_dirty).pack(anchor="w", pady=2)

        tk.Label(f, text="Snap to grid (units):", bg=C["card"],
                 fg=C["text2"], font=(C["sans"],8)).pack(anchor="w", pady=(10,2))
        snap_f = tk.Frame(f, bg=C["card"])
        snap_f.pack(fill="x")
        for v in [0.1, 0.25, 0.5, 1.0, 2.0]:
            tk.Radiobutton(snap_f, text=str(v), variable=self.snap_size,
                           value=v, bg=C["card"], fg=C["text2"],
                           font=(C["mono"],8), activebackground=C["card"]).pack(side="left", padx=4)

        tk.Label(f, text="BMD/SFD scale:", bg=C["card"],
                 fg=C["text2"], font=(C["sans"],8)).pack(anchor="w", pady=(10,2))
        ttk.Scale(f, from_=0.001, to=0.5, variable=self.bmd_scale,
                  orient="horizontal", command=lambda _: self._mark_dirty()).pack(fill="x", pady=2)

    # ─── Canvas ─────────────────────────────────────────────────────────────
    def _build_canvas(self, parent):
        self.canvas = tk.Canvas(parent, bg=C["bg"], bd=0, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        # Overlay toolbar (canvas-embedded)
        ov = tk.Frame(self.canvas, bg=C["bg3"], relief="flat")
        self.canvas.create_window(8, 8, window=ov, anchor="nw")
        for text, var in [("Grid", self.show_grid), ("Labels", self.show_labels),
                           ("Loads", self.show_loads), ("BMD", self.show_bmd),
                           ("SFD", self.show_sfd)]:
            b = tk.Checkbutton(ov, text=text, variable=var, bg=C["bg3"],
                               fg=C["text2"], font=(C["sans"],8),
                               activebackground=C["bg3"], indicatoron=False,
                               selectcolor=C["accent"], padx=5, pady=2, relief="flat",
                               command=self._mark_dirty)
            b.pack(side="left", padx=1)

        # HUD labels (coordinate display)
        self._hud_var = tk.StringVar(value="X: 0.00  Y: 0.00")
        self._hud_lbl = tk.Label(self.canvas, textvariable=self._hud_var,
                                 bg=C["bg2"], fg=C["text3"], font=(C["mono"],8))
        self.canvas.create_window(self.winfo_reqwidth()-8, 8,
                                  window=self._hud_lbl, anchor="ne", tags="hud")

        # Bindings
        self.canvas.bind("<ButtonPress-1>",   self._press)
        self.canvas.bind("<B1-Motion>",        self._drag)
        self.canvas.bind("<ButtonRelease-1>",  self._release)
        self.canvas.bind("<ButtonPress-3>",    self._right_click)
        self.canvas.bind("<MouseWheel>",        self._scroll)
        self.canvas.bind("<Motion>",            self._motion)
        self.canvas.bind("<Configure>",         self._on_resize)
        self.canvas.bind("<Double-Button-1>",   self._dbl_click)

        # Keyboard
        self.bind("<Shift-Button-1>", self._shift_click)
        self.bind("<n>", lambda e: self.set_mode("add_node"))
        self.bind("<N>", lambda e: self.set_mode("add_node"))
        self.bind("<m>", lambda e: self.set_mode("add_member"))
        self.bind("<M>", lambda e: self.set_mode("add_member"))
        self.bind("<Escape>", self._esc)
        self.bind("<Delete>", self._del_selected)
        self.bind("<BackSpace>", self._del_selected)
        self.bind("<a>", lambda e: self._run_analysis())
        self.bind("<A>", lambda e: self._run_analysis())
        self.bind("<Control-z>", lambda e: self._undo())
        self.bind("<Control-y>", lambda e: self._redo())
        self.bind("<Control-Z>", lambda e: self._redo())
        self.bind("<Control-s>", lambda e: self._save_json())
        self.bind("<Control-o>", lambda e: self._load_file())

    def _on_resize(self, e):
        # Reposition HUD
        self.canvas.coords("hud", e.width - 8, 8)
        self._mark_dirty()

    # ─── Coordinate transforms ──────────────────────────────────────────────
    def _w2s(self, wx, wy): return (self._cam_x + wx*self._cam_s, self._cam_y - wy*self._cam_s)
    def _s2w(self, sx, sy): return ((sx-self._cam_x)/self._cam_s, (self._cam_y-sy)/self._cam_s)
    def _snap(self, wx, wy):
        s = self.snap_size.get()
        return round(wx/s)*s, round(wy/s)*s

    # ─── Hit testing ────────────────────────────────────────────────────────
    def _node_at(self, sx, sy, r=10):
        best = None; bd2 = r*r
        for n in self.nodes:
            px,py = self._w2s(n["x"],n["y"])
            d2 = (px-sx)**2+(py-sy)**2
            if d2 < bd2: bd2=d2; best=n
        return best

    def _mem_at(self, sx, sy, tol=8):
        for m in self.members:
            nmap = {n["id"]:n for n in self.nodes}
            n1,n2 = nmap.get(m["node1"]),nmap.get(m["node2"])
            if not n1 or not n2: continue
            p1 = self._w2s(n1["x"],n1["y"]); p2 = self._w2s(n2["x"],n2["y"])
            dx,dy = p2[0]-p1[0], p2[1]-p1[1]; L2=dx*dx+dy*dy
            if L2==0: continue
            t=max(0,min(1,((sx-p1[0])*dx+(sy-p1[1])*dy)/L2))
            px,py = p1[0]+t*dx, p1[1]+t*dy
            if (sx-px)**2+(sy-py)**2 < tol*tol: return m
        return None

    # ─── Mouse events ───────────────────────────────────────────────────────
    def _press(self, e):
        self._lmx, self._lmy = e.x, e.y
        n = self._node_at(e.x, e.y)

        if self.mode == "add_node":
            wx, wy = self._snap(*self._s2w(e.x, e.y))
            self._place_node(wx, wy)
            return

        if self.mode == "add_member":
            if n:
                if self._mem_start is None:
                    self._mem_start = n
                    self._set_status(f"Node {n['id']} selected — click target node")
                    self._mark_dirty()
                elif n["id"] != self._mem_start["id"]:
                    self._place_member(self._mem_start, n)
                    self._mem_start = None
            return

        # Select mode
        m = self._mem_at(e.x, e.y) if not n else None
        if n:
            self._drag_node = n
            if self._sel_node != n or self._sel_mem is not None:
                self._sel_node = n; self._sel_mem = None
                self._show_properties(node=n)
                self._mark_dirty()
        elif m:
            if self._sel_mem != m or self._sel_node is not None:
                self._sel_mem = m; self._sel_node = None
                self._show_properties(member=m)
                self._mark_dirty()
        else:
            self._pan = True
            self.canvas.config(cursor="fleur")
            if self._sel_node or self._sel_mem:
                self._sel_node = None; self._sel_mem = None
                self._mark_dirty()

    def _drag(self, e):
        if self._pan:
            self._cam_x += e.x - self._lmx
            self._cam_y += e.y - self._lmy
            self._lmx, self._lmy = e.x, e.y
            self._mark_dirty()
        elif self._drag_node:
            wx, wy = self._snap(*self._s2w(e.x, e.y))
            if self._drag_node["x"] != wx or self._drag_node["y"] != wy:
                self._drag_node["x"] = wx; self._drag_node["y"] = wy
                self._mark_dirty()
        elif self.mode == "add_member" and self._mem_start:
            self._mark_dirty()

    def _release(self, e):
        if self._drag_node:
            self._save_state()
            self._render_node_list()
        self._pan = False
        self._drag_node = None
        if self.mode == "select":
            self.canvas.config(cursor="arrow")

    def _motion(self, e):
        self._hx, self._hy = e.x, e.y
        wx, wy = self._snap(*self._s2w(e.x, e.y))
        self._hwx, self._hwy_w = wx, wy

        n = self._node_at(e.x, e.y)
        m = self._mem_at(e.x, e.y) if not n else None
        changed = (n != self._hover_node) or (m != self._hover_mem)
        self._hover_node = n; self._hover_mem = m

        if changed: self._mark_dirty()
        # In member draw mode, also redraw for the rubber-band line
        if self.mode == "add_member" and self._mem_start:
            self._mark_dirty()

    def _scroll(self, e):
        f = 1.15 if e.delta > 0 else 0.87
        self._cam_x = e.x - f*(e.x - self._cam_x)
        self._cam_y = e.y - f*(e.y - self._cam_y)
        self._cam_s *= f
        self._mark_dirty()

    def _right_click(self, e):
        n = self._node_at(e.x, e.y)
        m = self._mem_at(e.x, e.y) if not n else None
        menu = tk.Menu(self, tearoff=0, bg=C["card"], fg=C["text"],
                       font=(C["sans"],9), activebackground=C["accent"],
                       activeforeground="white")
        if n:
            menu.add_command(label=f"Node {n['id']} Properties",
                             command=lambda: self._show_properties(node=n))
            menu.add_separator()
            menu.add_command(label="Delete Node",
                             command=lambda: self._del_node(self.nodes.index(n)))
        elif m:
            menu.add_command(label=f"Member {m['id']} Properties",
                             command=lambda: self._show_properties(member=m))
            menu.add_command(label="Add Point Load to Member",
                             command=lambda: self._add_pl(self.members.index(m)))
            menu.add_separator()
            menu.add_command(label="Delete Member",
                             command=lambda: self._del_member(self.members.index(m)))
        else:
            wx,wy = self._snap(*self._s2w(e.x,e.y))
            menu.add_command(label=f"Add Node here ({wx:.2f}, {wy:.2f})",
                             command=lambda: self._place_node(wx,wy))
        menu.tk_popup(e.x_root, e.y_root)

    def _dbl_click(self, e):
        n = self._node_at(e.x, e.y)
        m = self._mem_at(e.x, e.y) if not n else None
        if n: self._show_properties(node=n)
        elif m: self._show_properties(member=m)
        else:
            wx,wy = self._snap(*self._s2w(e.x,e.y))
            self._place_node(wx,wy)

    def _shift_click(self, e):
        wx,wy = self._snap(*self._s2w(e.x,e.y))
        self._place_node(wx,wy)

    def _esc(self, e=None):
        self._mem_start = None
        self.set_mode("select")
        self._mark_dirty()

    def _del_selected(self, e=None):
        if self._sel_node:
            idx = next((i for i,n in enumerate(self.nodes) if n is self._sel_node), None)
            if idx is not None: self._del_node(idx)
        elif self._sel_mem:
            idx = next((i for i,m in enumerate(self.members) if m is self._sel_mem), None)
            if idx is not None: self._del_member(idx)

    # ─── CRUD ───────────────────────────────────────────────────────────────
    def _place_node(self, wx, wy):
        nid = max((n["id"] for n in self.nodes), default=0) + 1
        self.nodes.append(default_node(nid, wx, wy))
        self._save_state(); self._render_node_list()
        self._set_status(f"Node {nid} added at ({wx:.2f}, {wy:.2f})")
        self._mark_dirty()

    def _place_member(self, n1, n2):
        mid = max((m["id"] for m in self.members), default=0) + 1
        try: E_=float(self._def_E.get()); A_=float(self._def_A.get()); I_=float(self._def_I.get())
        except: E_,A_,I_ = _E,_A,_I
        m = default_member(mid, n1["id"], n2["id"])
        m["E"]=E_; m["A"]=A_; m["I"]=I_
        self.members.append(m)
        self._save_state(); self._render_mem_list()
        self._set_status(f"Member {mid}: N{n1['id']}→N{n2['id']}")
        self._mark_dirty()

    def _add_node_dialog(self):
        """Simple dialog to add node with exact coords."""
        d = tk.Toplevel(self); d.title("Add Node"); d.configure(bg=C["bg2"])
        d.geometry("260x200"); d.transient(self); d.grab_set()
        tk.Label(d, text="Add Node", bg=C["bg2"], fg=C["text"],
                 font=(C["sans"],11,"bold")).pack(pady=(12,4))
        rows = [("X coordinate:", "0"), ("Y coordinate:", "0")]
        entries = []
        for lbl, default in rows:
            f = tk.Frame(d, bg=C["bg2"]); f.pack(fill="x", padx=20, pady=3)
            tk.Label(f, text=lbl, bg=C["bg2"], fg=C["text2"],
                     font=(C["sans"],9), width=16, anchor="w").pack(side="left")
            e = tk.Entry(f, width=10, bg=C["card"], fg=C["text"],
                         font=(C["mono"],9), relief="flat",
                         highlightbackground=C["border"], highlightthickness=1)
            e.insert(0, default); e.pack(side="left"); entries.append(e)

        # BC checkboxes
        bc_frame = tk.Frame(d, bg=C["bg2"]); bc_frame.pack(fill="x", padx=20, pady=4)
        tk.Label(bc_frame, text="Restrain:", bg=C["bg2"], fg=C["text2"],
                 font=(C["sans"],9)).pack(side="left")
        bc_u = tk.IntVar(); bc_v = tk.IntVar(); bc_t = tk.IntVar()
        for text, var in [("u",bc_u),("v",bc_v),("θ",bc_t)]:
            tk.Checkbutton(bc_frame, text=text, variable=var, bg=C["bg2"],
                           fg=C["text2"], font=(C["sans"],9),
                           activebackground=C["bg2"]).pack(side="left", padx=4)

        def ok():
            try:
                wx = float(entries[0].get()); wy = float(entries[1].get())
                nid = max((n["id"] for n in self.nodes), default=0) + 1
                node = default_node(nid, wx, wy)
                node["bc_u"]=bc_u.get(); node["bc_v"]=bc_v.get(); node["bc_theta"]=bc_t.get()
                self.nodes.append(node)
                self._save_state(); self._render_node_list()
                self._set_status(f"Node {nid} at ({wx}, {wy})")
                self._mark_dirty(); d.destroy()
            except ValueError: messagebox.showerror("Error","Invalid coordinates",parent=d)
        tk.Button(d, text="Add Node", bg=C["accent"], fg="white",
                  font=(C["sans"],9,"bold"), relief="flat", padx=10, pady=4,
                  cursor="hand2", command=ok).pack(pady=8)
        entries[0].focus_set()
        d.bind("<Return>", lambda e: ok())

    def _add_member_dialog(self):
        if len(self.nodes) < 2:
            messagebox.showinfo("Need nodes","Add at least 2 nodes first."); return
        d = tk.Toplevel(self); d.title("Add Member"); d.configure(bg=C["bg2"])
        d.geometry("280x200"); d.transient(self); d.grab_set()
        tk.Label(d, text="Add Member", bg=C["bg2"], fg=C["text"],
                 font=(C["sans"],11,"bold")).pack(pady=(12,4))
        node_ids = [str(n["id"]) for n in self.nodes]
        fields = [("From Node:", node_ids[0]), ("To Node:", node_ids[1] if len(node_ids)>1 else "")]
        combos = []
        for lbl, default in fields:
            f = tk.Frame(d, bg=C["bg2"]); f.pack(fill="x", padx=20, pady=4)
            tk.Label(f, text=lbl, bg=C["bg2"], fg=C["text2"],
                     font=(C["sans"],9), width=12, anchor="w").pack(side="left")
            cb = ttk.Combobox(f, values=node_ids, width=8, state="readonly")
            cb.set(default); cb.pack(side="left"); combos.append(cb)
        def ok():
            try:
                n1id = int(combos[0].get()); n2id = int(combos[1].get())
                if n1id == n2id: messagebox.showerror("Error","Same node!",parent=d); return
                nmap = {n["id"]:n for n in self.nodes}
                if n1id not in nmap or n2id not in nmap:
                    messagebox.showerror("Error","Node not found",parent=d); return
                self._place_member(nmap[n1id], nmap[n2id]); d.destroy()
            except ValueError: messagebox.showerror("Error","Invalid",parent=d)
        tk.Button(d, text="Add Member", bg=C["accent"], fg="white",
                  font=(C["sans"],9,"bold"), relief="flat", padx=10, pady=4,
                  cursor="hand2", command=ok).pack(pady=8)
        d.bind("<Return>", lambda e: ok())

    def _del_node(self, i):
        if i >= len(self.nodes): return
        nid = self.nodes[i]["id"]
        self.members = [m for m in self.members if m["node1"]!=nid and m["node2"]!=nid]
        self.nodes.pop(i)
        if self._sel_node and self._sel_node.get("id") == nid:
            self._sel_node = None
        self._save_state(); self._render_node_list(); self._render_mem_list()
        self._mark_dirty()

    def _del_member(self, i):
        if i >= len(self.members): return
        self.members.pop(i)
        self._sel_mem = None
        self._save_state(); self._render_mem_list(); self._mark_dirty()

    def _add_pl(self, mi):
        self.members[mi].setdefault("point_loads", []).append({"pos":0,"load":0})
        self._render_mem_list()

    def _del_pl(self, mi, ji):
        self.members[mi]["point_loads"].pop(ji)
        self._render_mem_list(); self._mark_dirty()

    def _apply_all(self):
        try:
            E_=float(self._def_E.get()); A_=float(self._def_A.get()); I_=float(self._def_I.get())
            for m in self.members: m["E"]=E_; m["A"]=A_; m["I"]=I_
            self._render_mem_list(); self._set_status("Applied E/A/I to all members.", ok=True)
        except ValueError: pass

    # ─── Properties Panel (popup on selection) ──────────────────────────────
    def _show_properties(self, node=None, member=None):
        if hasattr(self, "_prop_win") and self._prop_win and self._prop_win.winfo_exists():
            self._prop_win.destroy()

        d = tk.Toplevel(self)
        d.transient(self)
        d.configure(bg=C["bg2"])
        d.resizable(True, True)
        self._prop_win = d

        if node:
            d.title(f"Node {node['id']} Properties")
            d.geometry("320x380")
            self._sel_node = node; self._sel_mem = None

            tk.Label(d, text=f"Node {node['id']}", bg=C["bg2"], fg=C["accent"],
                     font=(C["sans"],12,"bold")).pack(pady=(10,4), padx=12, anchor="w")

            # Coordinates
            sec = self._prop_section(d, "Coordinates")
            coords = [("X coordinate (m)", "x"), ("Y coordinate (m)", "y")]
            for lbl, key in coords:
                self._prop_row(sec, lbl, node, key)

            # Forces
            sec2 = self._prop_section(d, "Applied Forces / Moment")
            for lbl, key in [("Force Fx (kN)", "Fx"), ("Force Fy (kN)", "Fy"),
                              ("Moment M (kN·m)", "M")]:
                self._prop_row(sec2, lbl, node, key)

            # Boundary conditions
            sec3 = self._prop_section(d, "Boundary Conditions (1=fixed)")
            bc_frame = tk.Frame(sec3, bg=C["card"]); bc_frame.pack(fill="x", padx=6, pady=4)
            for lbl, key in [("u (horiz)", "bc_u"), ("v (vert)", "bc_v"), ("θ (rot)", "bc_theta")]:
                var = tk.IntVar(value=node.get(key,0))
                cb = tk.Checkbutton(bc_frame, text=lbl, variable=var,
                                    bg=C["card"], fg=C["text"], font=(C["sans"],9),
                                    activebackground=C["card"])
                cb.pack(side="left", padx=6)
                def bc_cb(k=key, v=var):
                    node[k] = v.get(); self._render_node_list(); self._mark_dirty()
                var.trace_add("write", lambda *a, f=bc_cb: f())

            # Settlements
            sec4 = self._prop_section(d, "Prescribed Settlements")
            for lbl, key in [("Settlement u (m)", "dx"), ("Settlement v (m)", "dy"),
                              ("Settlement θ (rad)", "dtheta")]:
                self._prop_row(sec4, lbl, node, key)

            def on_close():
                self._render_node_list(); self._mark_dirty(); d.destroy()
            tk.Button(d, text="Done", bg=C["accent"], fg="white",
                      font=(C["sans"],9,"bold"), relief="flat", padx=12, pady=4,
                      cursor="hand2", command=on_close).pack(pady=8)

        elif member:
            d.title(f"Member {member['id']} Properties")
            d.geometry("340x480")
            self._sel_mem = member; self._sel_node = None

            tk.Label(d, text=f"Member {member['id']}  (N{member['node1']}→N{member['node2']})",
                     bg=C["bg2"], fg=C["purple"], font=(C["sans"],12,"bold")).pack(pady=(10,4), padx=12, anchor="w")

            # Connectivity
            sec = self._prop_section(d, "Connectivity")
            node_ids = [str(n["id"]) for n in self.nodes]
            for lbl, key in [("Start node", "node1"), ("End node", "node2")]:
                rf = tk.Frame(sec, bg=C["card"]); rf.pack(fill="x", padx=6, pady=2)
                tk.Label(rf, text=lbl, bg=C["card"], fg=C["text2"],
                         font=(C["sans"],9), width=16, anchor="w").pack(side="left")
                var = tk.StringVar(value=str(member.get(key,"")))
                cb = ttk.Combobox(rf, values=node_ids, textvariable=var, width=8)
                cb.pack(side="left")
                def conn_cb(ev, k=key, v=var):
                    try: member[k]=int(v.get()); self._render_mem_list(); self._mark_dirty()
                    except: pass
                cb.bind("<<ComboboxSelected>>", conn_cb)

            # Section
            sec2 = self._prop_section(d, "Section Properties")
            for lbl, key in [("E (kPa)", "E"), ("A (m²)", "A"), ("I (m⁴)", "I")]:
                self._prop_row(sec2, lbl, member, key)

            calc_f = tk.Frame(sec2, bg=C["card"])
            calc_f.pack(fill="x", padx=6, pady=4)
            tk.Label(calc_f, text="Rectangular:", bg=C["card"], fg=C["text3"], font=(C["sans"],8,"italic")).pack(side="left")

            tk.Label(calc_f, text="b(m):", bg=C["card"], fg=C["text2"], font=(C["mono"],8)).pack(side="left")
            b_var = tk.StringVar(value=str(member.get("b", 0.05)))
            b_ent = tk.Entry(calc_f, textvariable=b_var, width=5, bg=C["bg"], font=(C["mono"],8))
            b_ent.pack(side="left")

            tk.Label(calc_f, text="h(m):", bg=C["card"], fg=C["text2"], font=(C["mono"],8)).pack(side="left", padx=(4,0))
            h_var = tk.StringVar(value=str(member.get("h", 0.05)))
            h_ent = tk.Entry(calc_f, textvariable=h_var, width=5, bg=C["bg"], font=(C["mono"],8))
            h_ent.pack(side="left")

            def do_calc():
                try:
                    b_ = float(b_var.get()); h_ = float(h_var.get())
                    member["b"] = b_; member["h"] = h_
                    member["A"] = b_ * h_; member["I"] = (b_ * (h_**3)) / 12.0
                    self._mark_dirty()
                    self._show_properties(member=member)
                except ValueError: pass

            tk.Button(calc_f, text="Calc A & I", bg=C["blue"], fg="white", font=(C["sans"],8,"bold"), relief="flat", padx=4, pady=1, cursor="hand2", command=do_calc).pack(side="left", padx=6)

            # Loads
            sec3 = self._prop_section(d, "Distributed Loads")
            for lbl, key in [("UDL (kN/m)", "udl"),
                              ("UVL Start (kN/m)", "uvl_start"),
                              ("UVL End (kN/m)", "uvl_end")]:
                self._prop_row(sec3, lbl, member, key)

            # Point loads
            sec4 = self._prop_section(d, "Point Loads")
            self._pl_container = sec4
            self._refresh_pl_list(sec4, member)
            tk.Button(sec4, text="+ Add Point Load", bg=C["blue"], fg="white",
                      font=(C["sans"],8), relief="flat", padx=6, pady=2,
                      cursor="hand2",
                      command=lambda: (member.setdefault("point_loads", []).append({"pos":0,"load":0}),
                                       self._refresh_pl_list(sec4, member),
                                       self._render_mem_list())).pack(anchor="w", padx=6, pady=4)

            def on_close():
                self._render_mem_list(); self._mark_dirty(); d.destroy()
            tk.Button(d, text="Done", bg=C["accent"], fg="white",
                      font=(C["sans"],9,"bold"), relief="flat", padx=12, pady=4,
                      cursor="hand2", command=on_close).pack(pady=8)

        self._mark_dirty()

    def _prop_section(self, parent, title):
        tk.Label(parent, text=title, bg=C["bg2"], fg=C["text2"],
                 font=(C["sans"],8,"bold")).pack(anchor="w", padx=12, pady=(6,0))
        f = tk.Frame(parent, bg=C["card"], relief="flat")
        f.pack(fill="x", padx=8, pady=2)
        return f

    def _prop_row(self, parent, label, obj, key):
        rf = tk.Frame(parent, bg=C["card"]); rf.pack(fill="x", padx=6, pady=2)
        tk.Label(rf, text=label, bg=C["card"], fg=C["text2"],
                 font=(C["sans"],9), width=20, anchor="w").pack(side="left")
        var = tk.StringVar(value=str(obj.get(key,0)))
        e = tk.Entry(rf, textvariable=var, width=12, bg=C["bg"], fg=C["text"],
                     font=(C["mono"],9), relief="flat",
                     highlightbackground=C["border"], highlightthickness=1)
        e.pack(side="left", padx=4)
        def cb(*args, o=obj, k=key, v=var):
            try:
                val = float(v.get())
                if k in ("bc_u","bc_v","bc_theta","node1","node2"): val=int(val)
                o[k]=val; self._mark_dirty()
            except ValueError: pass
        var.trace_add("write", cb)
        return e

    def _refresh_pl_list(self, container, member):
        for w in container.winfo_children():
            if isinstance(w, tk.Frame): w.destroy()
        for j, pl in enumerate(member.get("point_loads",[])):
            rf = tk.Frame(container, bg=C["card"]); rf.pack(fill="x", padx=6, pady=1)
            tk.Label(rf, text=f"PL {j+1}:", bg=C["card"], fg=C["text3"],
                     font=(C["mono"],8), width=5).pack(side="left")
            for lbl, key in [("pos (m)", "pos"), ("P (kN)", "load")]:
                tk.Label(rf, text=lbl, bg=C["card"], fg=C["text2"],
                         font=(C["sans"],8)).pack(side="left", padx=(4,0))
                var = tk.StringVar(value=str(pl[key]))
                e = tk.Entry(rf, textvariable=var, width=8, bg=C["bg"], fg=C["text"],
                             font=(C["mono"],8), relief="flat",
                             highlightbackground=C["border"], highlightthickness=1)
                e.pack(side="left", padx=2)
                def plcb(ev=None, ji=j, k=key, v=var):
                    try: member["point_loads"][ji][k]=float(v.get()); self._mark_dirty()
                    except: pass
                e.bind("<FocusOut>", plcb); e.bind("<Return>", plcb)
            tk.Button(rf, text="✕", bg=C["card"], fg=C["red"], font=(C["sans"],8),
                      relief="flat", cursor="hand2",
                      command=lambda ji=j: (member["point_loads"].pop(ji),
                                            self._refresh_pl_list(container, member),
                                            self._render_mem_list())).pack(side="left", padx=2)

    # ─── Redraw (dirty flag + scheduling) ───────────────────────────────────
    def _mark_dirty(self):
        self._dirty = True

    def _schedule_redraw(self):
        """~60fps loop that only redraws when dirty."""
        if self._dirty:
            self._redraw()
            self._dirty = False
        self.after(16, self._schedule_redraw)

    def _hud_loop(self):
        """Lightweight HUD update at 15fps — never triggers full redraw."""
        wx, wy = self._s2w(self._hx, self._hy)
        snx, sny = self._snap(wx, wy)
        self._hud_var.set(f"X: {snx:.2f}  Y: {sny:.2f}")
        if self._hud_after: self.after_cancel(self._hud_after)
        self._hud_after = self.after(67, self._hud_loop)

    def _redraw(self):
        cv = self.canvas
        cv.delete("all")
        W = cv.winfo_width(); H = cv.winfo_height()
        if W < 2 or H < 2: return

        # Reposition overlay frame
        cv.create_window(8, 8, window=cv.winfo_children()[0], anchor="nw", tags="ov")
        cv.create_window(W-8, 8, window=self._hud_lbl, anchor="ne", tags="hud")

        # ── Grid ────────────────────────────────────────────────────────────
        if self.show_grid.get():
            s = max(self._cam_s, 8)
            ox = self._cam_x % s; oy = self._cam_y % s
            grid_col = blend(C["border"], 0x30)
            x = ox
            while x < W: cv.create_line(x,0,x,H, fill=grid_col, width=0.5); x += s
            y = oy
            while y < H: cv.create_line(0,y,W,y, fill=grid_col, width=0.5); y += s
            # Origin axes
            ox0, oy0 = self._w2s(0, 0)
            cv.create_line(ox0, 0, ox0, H, fill=blend(C["text3"], 0x40), width=1)
            cv.create_line(0, oy0, W, oy0, fill=blend(C["text3"], 0x40), width=1)

        nmap = {n["id"]:n for n in self.nodes}

        # ── Rubber-band member line ──────────────────────────────────────────
        if self.mode == "add_member" and self._mem_start:
            px, py = self._w2s(self._mem_start["x"], self._mem_start["y"])
            cv.create_line(px, py, self._hx, self._hy,
                           fill=C["green"], dash=(5,4), width=2)
            cv.create_oval(px-8, py-8, px+8, py+8,
                           outline=C["green"], fill=blend(C["green"], 0x44), width=2)

        # ── Add-node preview ────────────────────────────────────────────────
        if self.mode == "add_node":
            snx, sny = self._snap(*self._s2w(self._hx, self._hy))
            px, py = self._w2s(snx, sny)
            cv.create_oval(px-8, py-8, px+8, py+8,
                           outline=C["accent"], fill=blend(C["accent"], 0x33),
                           width=2, dash=(4,3))
            cv.create_text(px+14, py-12, text=f"({snx:.2f}, {sny:.2f})",
                           fill=C["accent"], font=(C["mono"],8))

        # ── Deformed shape ──────────────────────────────────────────────────
        if self.results and self.show_deform.get():
            dmap = {r["node"]:r for r in self.results["nodal_disp"]}
            scale = self._cam_s * 10
            for m in self.members:
                n1,n2 = nmap.get(m["node1"]),nmap.get(m["node2"])
                if not n1 or not n2: continue
                r1,r2 = dmap.get(n1["id"]),dmap.get(n2["id"])
                if not r1 or not r2: continue
                p1 = self._w2s(n1["x"]+r1["u"]*scale/self._cam_s,
                               n1["y"]+r1["v"]*scale/self._cam_s)
                p2 = self._w2s(n2["x"]+r2["u"]*scale/self._cam_s,
                               n2["y"]+r2["v"]*scale/self._cam_s)
                cv.create_line(*p1,*p2, fill=C["red"], width=2, dash=(7,4))

        # ── BMD/SFD ──────────────────────────────────────────────────────────
        if self.results and (self.show_bmd.get() or self.show_sfd.get()):
            self._draw_bmd_sfd(cv, nmap)

        # ── Members ─────────────────────────────────────────────────────────
        for m in self.members:
            n1,n2 = nmap.get(m["node1"]),nmap.get(m["node2"])
            if not n1 or not n2: continue
            p1=self._w2s(n1["x"],n1["y"]); p2=self._w2s(n2["x"],n2["y"])
            is_sel = m is self._sel_mem
            is_hov = m is self._hover_mem
            col = C["accent"] if is_sel else (blend(C["green"], 0xcc) if is_hov else C["green"])
            width = 5 if is_sel else (4 if is_hov else 3)
            cv.create_line(*p1,*p2, fill=col, width=width, capstyle=tk.ROUND)

            dx,dy = p2[0]-p1[0], p2[1]-p1[1]
            plen = math.hypot(dx,dy) or 1
            nx,ny = -dy/plen, dx/plen  # normal direction

            if self.show_loads.get():
                self._draw_member_loads(cv, m, p1, p2, dx, dy, nx, ny, n1, n2)

            # Member ID badge
            if self.show_labels.get() or is_hov or is_sel:
                mx_,my_ = (p1[0]+p2[0])/2, (p1[1]+p2[1])/2
                cv.create_oval(mx_-10,my_-10,mx_+10,my_+10,
                               fill=C["bg"], outline=col, width=1.5)
                cv.create_text(mx_,my_, text=str(m["id"]),
                               fill=col, font=(C["mono"],8,"bold"))

        # ── Nodes ────────────────────────────────────────────────────────────
        for n in self.nodes:
            px,py = self._w2s(n["x"],n["y"])
            is_sel = n is self._sel_node
            is_hov = n is self._hover_node
            bc_u,bc_v,bc_t = n.get("bc_u",0),n.get("bc_v",0),n.get("bc_theta",0)
            is_fixed = bc_u and bc_v

            col = C["red"] if (bc_u or bc_v) else C["blue"]
            if is_sel: col = C["accent"]

            # Selection ring
            if is_sel:
                cv.create_oval(px-14,py-14,px+14,py+14,
                               fill=blend(col,0x33), outline=col, width=2)
            elif is_hov:
                cv.create_oval(px-11,py-11,px+11,py+11,
                               fill=blend(col,0x22), outline=blend(col,0x88), width=1)

            # Support symbols
            self._draw_support(cv, n, px, py, bc_u, bc_v, bc_t, col)

            # Node dot
            r = 6
            cv.create_oval(px-r,py-r,px+r,py+r, fill=col, outline=C["bg"], width=1.5)
            cv.create_oval(px-2,py-2,px+2,py+2, fill=C["bg"])

            # Label
            if self.show_labels.get() or is_hov or is_sel:
                cv.create_text(px, py-17, text=str(n["id"]),
                               fill=col, font=(C["sans"],9,"bold"))
                if is_sel:
                    cv.create_text(px, py+20, text=f"({n['x']:.2f}, {n['y']:.2f})",
                                   fill=C["text3"], font=(C["mono"],7))

            # Nodal loads
            if self.show_loads.get():
                self._draw_nodal_load(cv, n, px, py)

            # Reactions
            if self.results and self.show_rxns.get():
                self._draw_reaction(cv, n, px, py)

        # ── Axes indicator ───────────────────────────────────────────────────
        cv.create_line(16,H-16,52,H-16, fill=C["red"], width=2,
                       arrow=tk.LAST, arrowshape=(6,8,3))
        cv.create_text(58,H-16, text="X", fill=C["red"], font=(C["mono"],9,"bold"))
        cv.create_line(16,H-16,16,H-52, fill=C["green"], width=2,
                       arrow=tk.LAST, arrowshape=(6,8,3))
        cv.create_text(16,H-58, text="Y", fill=C["green"], font=(C["mono"],9,"bold"))

        # ── Node/member count ─────────────────────────────────────────────────
        cv.create_text(W-8, H-8, anchor="se",
                       text=f"{len(self.nodes)} nodes  {len(self.members)} members",
                       fill=C["text3"], font=(C["mono"],8))

    def _draw_support(self, cv, n, px, py, bc_u, bc_v, bc_t, col):
        if bc_u and bc_v:
            # Fixed or pin — draw triangle
            pts = [px, py, px-12, py+20, px+12, py+20]
            cv.create_polygon(pts, fill=blend(col, 0x44), outline=col, width=1.5)
            if bc_t:
                # Fixed: solid line + hatching
                cv.create_line(px-15, py+22, px+15, py+22, fill=col, width=2)
                for k in range(-2, 4):
                    cv.create_line(px+k*5-5, py+23, px+k*5-9, py+30,
                                   fill=blend(col, 0x99), width=1)
            else:
                # Pin: circle under triangle
                cv.create_oval(px-5, py+18, px+5, py+28, fill=C["bg"], outline=col, width=1.5)
                cv.create_line(px-15, py+30, px+15, py+30, fill=col, width=1.5)
        elif bc_v and not bc_u:
            # Roller (vertical only)
            cv.create_oval(px-6, py+6, px+6, py+18, fill=blend(col,0x44), outline=col, width=1.5)
            cv.create_line(px-12, py+22, px+12, py+22, fill=col, width=1.5)
        elif bc_u and not bc_v:
            # Horizontal roller
            cv.create_oval(px+6, py-6, px+18, py+6, fill=blend(col,0x44), outline=col, width=1.5)
            cv.create_line(px+20, py-12, px+20, py+12, fill=col, width=1.5)
        elif bc_t and not bc_u and not bc_v:
            # Rotational spring / pin
            cv.create_arc(px-8, py-8, px+8, py+8, start=0, extent=360,
                          outline=col, width=1.5, style=tk.ARC)

    def _draw_member_loads(self, cv, m, p1, p2, dx, dy, nx, ny, n1, n2):
        udl = m.get("udl",0)
        if udl != 0:
            d_ = 1 if udl > 0 else -1
            arrow_len = 20
            for t in [0.12, 0.25, 0.38, 0.52, 0.65, 0.78, 0.90]:
                bx,by = p1[0]+t*dx, p1[1]+t*dy
                ax,ay = bx+nx*arrow_len*d_, by+ny*arrow_len*d_
                self.canvas.create_line(ax,ay,bx,by, fill=C["blue"], width=1.5,
                                        arrow=tk.LAST, arrowshape=(5,7,3))
            # UDL outline
            self.canvas.create_line(
                p1[0]+nx*arrow_len*d_, p1[1]+ny*arrow_len*d_,
                p2[0]+nx*arrow_len*d_, p2[1]+ny*arrow_len*d_,
                fill=blend(C["blue"],0x99), width=1, dash=(4,3))
            if self.show_labels.get():
                mx_,my_ = (p1[0]+p2[0])/2, (p1[1]+p2[1])/2
                self.canvas.create_text(mx_+nx*30*d_, my_+ny*30*d_,
                                        text=f"w={udl}kN/m", fill=C["blue"],
                                        font=(C["mono"],8))

        # UVL
        us,ue = m.get("uvl_start",0), m.get("uvl_end",0)
        if us!=0 or ue!=0:
            steps = 7
            try:
                L_ = math.hypot(n2["x"]-n1["x"], n2["y"]-n1["y"])
            except: L_=1
            for k in range(steps+1):
                t = k/steps
                w = us + (ue-us)*t
                if abs(w)<1e-9: continue
                d_ = 1 if w>0 else -1
                h = min(abs(w)*2+10, 35)
                bx,by = p1[0]+t*dx, p1[1]+t*dy
                ax,ay = bx+nx*h*d_, by+ny*h*d_
                self.canvas.create_line(ax,ay,bx,by, fill=C["purple"], width=1.2,
                                        arrow=tk.LAST, arrowshape=(4,6,3))

        # Point loads
        if m.get("point_loads"):
            try:
                Lmem = math.hypot(n2["x"]-n1["x"], n2["y"]-n1["y"])
            except: Lmem=1
            for pl in m["point_loads"]:
                try:
                    pos=pl["pos"]; P=pl["load"]
                    t = pos/Lmem if Lmem>0 else 0
                    t = max(0,min(1,t))
                    d_ = 1 if P>0 else -1
                    h = min(abs(P)*1.5+20, 50)
                    bx,by = p1[0]+t*dx, p1[1]+t*dy
                    ax,ay = bx+nx*h*d_, by+ny*h*d_
                    self.canvas.create_line(ax,ay,bx,by, fill=C["amber"], width=2,
                                            arrow=tk.LAST, arrowshape=(6,8,4))
                    if self.show_labels.get():
                        self.canvas.create_text(ax+nx*12*d_,ay+ny*12*d_,
                                                text=f"{P}kN", fill=C["amber"],
                                                font=(C["mono"],8))
                except: pass

    def _draw_nodal_load(self, cv, n, px, py):
        Fx = n.get("Fx",0); Fy = n.get("Fy",0); M = n.get("M",0)
        if Fx:
            d_=1 if Fx>0 else -1; L=min(abs(Fx)*2+30,55)
            cv.create_line(px-L*d_,py, px-5*d_,py, fill=C["amber"], width=2,
                           arrow=tk.LAST, arrowshape=(7,9,4))
            if self.show_labels.get():
                cv.create_text(px-L*d_-8,py-8, text=f"{Fx}kN",
                               fill=C["amber"], font=(C["mono"],8))
        if Fy:
            d_=1 if Fy>0 else -1; L=min(abs(Fy)*2+30,55)
            cv.create_line(px,py+L*d_, px,py+5*d_, fill=C["amber"], width=2,
                           arrow=tk.LAST, arrowshape=(7,9,4))
            if self.show_labels.get():
                cv.create_text(px+12,py+L*d_+8, text=f"{Fy}kN",
                               fill=C["amber"], font=(C["mono"],8))
        if M:
            r=16; d_=1 if M>0 else -1
            cv.create_arc(px-r,py-r,px+r,py+r, start=30*d_, extent=300*d_,
                          outline=C["amber"], width=2, style=tk.ARC)

    def _draw_reaction(self, cv, n, px, py):
        rxns = [r for r in self.results["reactions"] if r["node"]==n["id"]]
        if not rxns: return
        rx = rxns[0]
        if abs(rx.get("Rx",0))>0.001:
            Rx=rx["Rx"]; d_=1 if Rx>0 else -1
            cv.create_line(px-48*d_,py, px-7*d_,py, fill=C["purple"], width=2,
                           arrow=tk.LAST, arrowshape=(6,8,3))
            if self.show_labels.get():
                cv.create_text(px-54*d_,py-9, text=f"{Rx:.2f}",
                               fill=C["purple"], font=(C["mono"],8))
        if abs(rx.get("Ry",0))>0.001:
            Ry=rx["Ry"]; d_=1 if Ry>0 else -1
            cv.create_line(px,py+48*d_, px,py+7*d_, fill=C["purple"], width=2,
                           arrow=tk.LAST, arrowshape=(6,8,3))
            if self.show_labels.get():
                cv.create_text(px+12,py+52*d_, text=f"{Ry:.2f}",
                               fill=C["purple"], font=(C["mono"],8))

    def _draw_bmd_sfd(self, cv, nmap):
        sc = self.bmd_scale.get() * self._cam_s
        for mf in self.results["member_forces"]:
            n1,n2 = nmap.get(mf["node1"]),nmap.get(mf["node2"])
            if not n1 or not n2: continue
            p1=self._w2s(n1["x"],n1["y"]); p2=self._w2s(n2["x"],n2["y"])
            dx,dy = p2[0]-p1[0], p2[1]-p1[1]
            plen=math.hypot(dx,dy) or 1
            nx,ny = -dy/plen, dx/plen

            # Simple linear BMD (exact for no distributed loads, approximate otherwise)
            M1,M2 = mf["M1"], mf["M2"]
            if self.show_bmd.get():
                pts_bmd = []
                for t in [i/20 for i in range(21)]:
                    M = M1*(1-t) + M2*t   # linear interpolation
                    bx = p1[0]+t*dx + nx*M*sc
                    by = p1[1]+t*dy + ny*M*sc
                    pts_bmd.extend([bx, by])
                pts_bmd = [p1[0],p1[1]] + pts_bmd + [p2[0],p2[1],p1[0],p1[1]]
                cv.create_polygon(pts_bmd, fill=blend(C["accent"],0x33),
                                  outline=C["accent"], width=1.5)

            V1,V2 = mf["FV1"], mf["FV2"]
            if self.show_sfd.get():
                pts_sfd = [p1[0],p1[1],
                           p1[0]+nx*V1*sc, p1[1]+ny*V1*sc,
                           p2[0]+nx*V2*sc, p2[1]+ny*V2*sc,
                           p2[0],p2[1]]
                cv.create_polygon(pts_sfd, fill=blend(C["blue"],0x33),
                                  outline=C["blue"], width=1.5)

    # ─── Analysis ───────────────────────────────────────────────────────────
    def _run_analysis(self):
        if not self.nodes or not self.members:
            self._set_status("Add nodes and members first.", error=True); return
        self._set_status("Analysing…")
        self.update_idletasks()
        try:
            self.results = solve(self.nodes, self.members)
            self._render_results()
            self.nb.select(2)  # jump to Results tab
            self._set_status(
                f"✓ Analysis complete — {len(self.nodes)} nodes, {len(self.members)} members.", ok=True)
        except Exception as ex:
            self.results = None
            self._set_status(f"Error: {ex}", error=True)
            messagebox.showerror("Analysis Error", str(ex))
        self._mark_dirty()

    def _render_results(self):
        r = self.results
        if not r: return

        # Displacements
        t = self._res_tabs["Displacements"]
        self._fill_tree(t, ("Node","u (m)","v (m)","θ (rad)"),
                        [(d["node"],f"{d['u']:.6e}",f"{d['v']:.6e}",f"{d['theta']:.6e}")
                         for d in r["nodal_disp"]])

        # Reactions
        t = self._res_tabs["Reactions"]
        self._fill_tree(t, ("Node","Rx (kN)","Ry (kN)","M (kN·m)"),
                        [(rx["node"],f"{rx['Rx']:.4f}",f"{rx['Ry']:.4f}",f"{rx['M']:.4f}")
                         for rx in r["reactions"]])

        # Member forces
        t = self._res_tabs["Member Forces"]
        self._fill_tree(t,
            ("M","N1→N2","L(m)","∠°","FA₁","FV₁","M₁","FA₂","FV₂","M₂"),
            [(f["member"],f"{f['node1']}→{f['node2']}",
              f"{f['L']:.2f}",f"{f['angle_deg']:.1f}",
              f"{f['FA1']:.3f}",f"{f['FV1']:.3f}",f"{f['M1']:.3f}",
              f"{f['FA2']:.3f}",f"{f['FV2']:.3f}",f"{f['M2']:.3f}")
             for f in r["member_forces"]])

        # BMD/SFD summary
        t = self._res_tabs["BMD/SFD"]
        self._fill_tree(t,
            ("M","M₁ (kNm)","M₂ (kNm)","FV₁ (kN)","FV₂ (kN)"),
            [(f["member"],f"{f['M1']:.4f}",f"{f['M2']:.4f}",
              f"{f['FV1']:.4f}",f"{f['FV2']:.4f}")
             for f in r["member_forces"]])

    def _fill_tree(self, parent, cols, rows):
        for w in parent.winfo_children(): w.destroy()
        f = tk.Frame(parent, bg=C["card"]); f.pack(fill="both", expand=True)
        vsb = ttk.Scrollbar(f, orient="vertical")
        vsb.pack(side="right", fill="y")
        hsb = ttk.Scrollbar(f, orient="horizontal")
        hsb.pack(side="bottom", fill="x")
        tv = ttk.Treeview(f, columns=cols, show="headings",
                          yscrollcommand=vsb.set, xscrollcommand=hsb.set, height=8)
        tv.pack(fill="both", expand=True)
        vsb.config(command=tv.yview); hsb.config(command=tv.xview)
        for col in cols:
            w = 55 if len(col)<5 else 90
            tv.heading(col, text=col); tv.column(col, width=w, anchor="center", minwidth=40)
        for i, row in enumerate(rows):
            tv.insert("","end", values=row, tags=("even" if i%2==0 else "odd",))
        tv.tag_configure("even", background=C["card"])
        tv.tag_configure("odd",  background=C["bg2"])

    # ─── Fit View ────────────────────────────────────────────────────────────
    def _fit_view(self):
        if not self.nodes: return
        xs = [n["x"] for n in self.nodes]; ys = [n["y"] for n in self.nodes]
        xmin,xmax,ymin,ymax = min(xs),max(xs),min(ys),max(ys)
        W = self.canvas.winfo_width() or 800; H = self.canvas.winfo_height() or 600
        pad = 80
        rw = xmax-xmin or 1; rh = ymax-ymin or 1
        s = min((W-pad*2)/rw, (H-pad*2)/rh, 200)
        self._cam_s = s
        self._cam_x = W/2 - (xmin+xmax)/2*s
        self._cam_y = H/2 + (ymin+ymax)/2*s
        self._mark_dirty()

    # ─── Clear / Undo / Redo ─────────────────────────────────────────────────
    def _clear_all(self):
        if not messagebox.askyesno("Clear All","Delete all nodes and members?"): return
        self.nodes=[]; self.members=[]; self.results=None; self._sel_node=None; self._sel_mem=None
        self._save_state(); self._render_node_list(); self._render_mem_list()
        for name, t in self._res_tabs.items():
            for w in t.winfo_children(): w.destroy()
            tk.Label(t, text="Run ▶ Analyse to see results.",
                     bg=C["card"],fg=C["text3"],font=(C["sans"],9)).pack(expand=True)
        self._set_status("Cleared."); self._mark_dirty()

    def _save_state(self):
        state = {"nodes":copy.deepcopy(self.nodes),"members":copy.deepcopy(self.members)}
        self._history = self._history[:self._hidx+1]
        self._history.append(state); self._hidx += 1

    def _undo(self):
        if self._hidx > 0:
            self._hidx -= 1
            s = self._history[self._hidx]
            self.nodes=copy.deepcopy(s["nodes"]); self.members=copy.deepcopy(s["members"])
            self.results=None; self._sel_node=None; self._sel_mem=None
            self._render_node_list(); self._render_mem_list()
            self._set_status("Undone.", info=True); self._mark_dirty()

    def _redo(self):
        if self._hidx < len(self._history)-1:
            self._hidx += 1
            s = self._history[self._hidx]
            self.nodes=copy.deepcopy(s["nodes"]); self.members=copy.deepcopy(s["members"])
            self.results=None; self._sel_node=None; self._sel_mem=None
            self._render_node_list(); self._render_mem_list()
            self._set_status("Redone.", info=True); self._mark_dirty()

    # ─── Save / Load / Export ────────────────────────────────────────────────
    def _save_json(self):
        path = filedialog.asksaveasfilename(defaultextension=".json",
                                            filetypes=[("JSON","*.json"),("All","*.*")],
                                            title="Save Model")
        if not path: return
        with open(path,"w") as f:
            json.dump({"nodes":self.nodes,"members":self.members}, f, indent=2)
        self._set_status(f"Saved → {path}", ok=True)

    def _load_file(self):
        path = filedialog.askopenfilename(filetypes=[("Model Files", "*.json;*.xlsx"), ("JSON","*.json"), ("Excel","*.xlsx"), ("All","*.*")],
                                          title="Load Model")
        if not path: return
        try:
            if path.endswith('.xlsx'):
                import openpyxl
                wb = openpyxl.load_workbook(path, data_only=True)
                
                # Load Nodes
                ws_node = next((wb[sheetname] for sheetname in wb.sheetnames if "node" in sheetname.lower()), None)
                new_nodes = []
                if ws_node:
                    for row in ws_node.iter_rows(min_row=2, values_only=True):
                        if not row or row[0] is None: continue
                        nid = int(row[0])
                        x = float(row[1] or 0)
                        y = float(row[2] or 0)
                        u = int(row[3]) if row[3] is not None else 1
                        v = int(row[4]) if row[4] is not None else 1
                        theta = int(row[5]) if row[5] is not None else 1
                        H = float(row[6] or 0)
                        V = float(row[7] or 0)
                        M = float(row[8] or 0)
                        
                        node = default_node(nid, x, y)
                        node["bc_u"] = 1 - u
                        node["bc_v"] = 1 - v
                        node["bc_theta"] = 1 - theta
                        node["Fx"] = H; node["Fy"] = V; node["M"] = M
                        new_nodes.append(node)
                
                # Load Members
                ws_mem = next((wb[sheetname] for sheetname in wb.sheetnames if "member" in sheetname.lower()), None)
                new_members = []
                if ws_mem:
                    for row in ws_mem.iter_rows(min_row=2, values_only=True):
                        if not row or row[0] is None: continue
                        mid = int(row[0])
                        n1 = int(row[1])
                        n2 = int(row[2])
                        m = default_member(mid, n1, n2)
                        
                        load = float(row[4] or 0)
                        pos = float(row[5] or 0)
                        if load != 0 or pos != 0:
                            m["point_loads"] = [{"pos": pos, "load": load}]
                            
                        m["udl"] = float(row[7] or 0)
                        m["uvl_start"] = float(row[8] or 0)
                        m["uvl_end"] = float(row[9] or 0)
                        
                        if len(row) > 10 and row[10] is not None: m["A"] = float(row[10])
                        if len(row) > 11 and row[11] is not None: m["I"] = float(row[11])
                        if len(row) > 12 and row[12] is not None: m["E"] = float(row[12])
                        
                        new_members.append(m)
                
                self.nodes = new_nodes
                self.members = new_members
            else:
                with open(path) as f: data = json.load(f)
                self.nodes = data.get("nodes",[])
                self.members = data.get("members",[])
                
            for m in self.members: m.setdefault("point_loads", [])
            self.results = None; self._sel_node = None; self._sel_mem = None
            self._save_state(); self._render_node_list(); self._render_mem_list()
            self.after(50, self._fit_view)
            self._set_status(f"Loaded: {path}", ok=True)
        except ImportError:
            messagebox.showerror("Load Error", "The 'openpyxl' module is required to load Excel files.")
        except Exception as ex:
            messagebox.showerror("Load Error", str(ex))

    def _export_csv(self):
        if not self.results:
            messagebox.showinfo("No Results","Run analysis first."); return
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            filetypes=[("CSV","*.csv"),("All","*.*")],
                                            title="Export Results")
        if not path: return
        r = self.results
        with open(path,"w",newline="") as f:
            w = csv.writer(f)
            w.writerow(["=== CIL3060 Frame Analysis Results ==="])
            w.writerow([])
            w.writerow(["NODAL DISPLACEMENTS"])
            w.writerow(["Node","u (m)","v (m)","theta (rad)"])
            for d in r["nodal_disp"]:
                w.writerow([d["node"],d["u"],d["v"],d["theta"]])
            w.writerow([])
            w.writerow(["REACTIONS"])
            w.writerow(["Node","Rx (kN)","Ry (kN)","M (kNm)"])
            for rx in r["reactions"]:
                w.writerow([rx["node"],rx["Rx"],rx["Ry"],rx["M"]])
            w.writerow([])
            w.writerow(["MEMBER END FORCES (Local)"])
            w.writerow(["Member","N1","N2","L(m)","Angle(deg)",
                        "FA1(kN)","FV1(kN)","M1(kNm)","FA2(kN)","FV2(kN)","M2(kNm)"])
            for mf in r["member_forces"]:
                w.writerow([mf["member"],mf["node1"],mf["node2"],
                             f"{mf['L']:.4f}",f"{mf['angle_deg']:.2f}",
                             f"{mf['FA1']:.6f}",f"{mf['FV1']:.6f}",f"{mf['M1']:.6f}",
                             f"{mf['FA2']:.6f}",f"{mf['FV2']:.6f}",f"{mf['M2']:.6f}"])
        self._set_status(f"Exported → {path}", ok=True)

    # ─── Status bar ─────────────────────────────────────────────────────────
    def _set_status(self, msg, error=False, ok=False, info=False):
        self._status_var.set(msg)
        col = C["red"] if error else (C["green"] if ok else (C["blue"] if info else C["text3"]))
        self._status_lbl.config(fg=col)


# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    app = FrameApp()
    app.mainloop()
