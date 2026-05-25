"""
src/dashboard/app.py — Thumalien v2 Dashboard Premium
Dark theme · DM Sans + Space Mono · Glassmorphism · 5 pages
"""
import json
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parents[2]))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Thumalien · Fake News Intelligence",
                   page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600;700&display=swap');
:root{--bg:#050810;--surface:#0c1220;--card:#101828;--card2:#141f30;--border:rgba(99,179,237,.12);
--glow:rgba(99,179,237,.35);--cyan:#63b3ed;--cyan2:#90cdf4;--violet:#9f7aea;--violet2:#b794f4;
--green:#68d391;--red:#fc8181;--orange:#f6ad55;--text:#e2e8f0;--muted:#94a3b8;--dim:#4a5568;
--mono:'Space Mono',monospace;--sans:'DM Sans',sans-serif;}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"],.main,.block-container{
background:var(--bg)!important;color:var(--text)!important;font-family:var(--sans)!important;}
[data-testid="stAppViewContainer"]::before{content:'';position:fixed;inset:0;pointer-events:none;
background:radial-gradient(ellipse 80% 50% at 20% 10%,rgba(99,179,237,.06),transparent 60%),
radial-gradient(ellipse 60% 40% at 80% 80%,rgba(159,122,234,.05),transparent 60%);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0a1628,#060e1c)!important;
border-right:1px solid var(--border)!important;}
[data-testid="stSidebar"] *{font-family:var(--sans)!important;color:var(--muted)!important;}
.block-container{padding:1.5rem 2rem 3rem!important;max-width:1400px!important;}
h1,h2,h3{font-family:var(--sans)!important;color:var(--text)!important;letter-spacing:-.02em!important;}
hr{border:none!important;border-top:1px solid var(--border)!important;margin:1.5rem 0!important;}
[data-testid="stMetric"]{background:var(--card)!important;border:1px solid var(--border)!important;
border-radius:12px!important;padding:1rem 1.2rem!important;transition:.22s!important;}
[data-testid="stMetric"]:hover{border-color:var(--glow)!important;box-shadow:0 0 24px rgba(99,179,237,.15)!important;}
[data-testid="stMetricLabel"]{color:var(--muted)!important;font-size:.72rem!important;font-weight:600!important;
text-transform:uppercase!important;letter-spacing:.08em!important;}
[data-testid="stMetricValue"]{color:var(--cyan2)!important;font-family:var(--mono)!important;
font-size:1.8rem!important;font-weight:700!important;}
.stButton>button{background:linear-gradient(135deg,#1a4a6e,#2d3a5e)!important;
border:1px solid var(--glow)!important;border-radius:12px!important;color:var(--cyan2)!important;
font-family:var(--sans)!important;font-weight:600!important;transition:.22s!important;}
.stButton>button:hover{box-shadow:0 0 20px rgba(99,179,237,.3)!important;transform:translateY(-1px)!important;}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,var(--cyan),var(--violet))!important;
color:#050810!important;border:none!important;font-weight:700!important;}
.stTextArea textarea,.stTextInput input{background:var(--card)!important;
border:1px solid var(--border)!important;border-radius:6px!important;color:var(--text)!important;}
.stTextArea textarea:focus,.stTextInput input:focus{border-color:var(--cyan)!important;
box-shadow:0 0 0 2px rgba(99,179,237,.2)!important;}
[data-baseweb="select"]>div{background:var(--card)!important;border:1px solid var(--border)!important;
border-radius:6px!important;color:var(--text)!important;}
[data-testid="stDataFrame"]{border:1px solid var(--border)!important;border-radius:12px!important;}
[data-testid="stDataFrame"] th{background:var(--surface)!important;color:var(--muted)!important;
font-size:.72rem!important;text-transform:uppercase!important;letter-spacing:.08em!important;}
[data-testid="stDataFrame"] td{background:var(--card)!important;color:var(--text)!important;font-size:.875rem!important;}
.stSuccess{background:rgba(104,211,145,.08)!important;border-color:rgba(104,211,145,.3)!important;}
.stWarning{background:rgba(246,173,85,.08)!important;border-color:rgba(246,173,85,.3)!important;}
.stError{background:rgba(252,129,129,.08)!important;border-color:rgba(252,129,129,.3)!important;}
.stInfo{background:rgba(99,179,237,.08)!important;border-color:rgba(99,179,237,.3)!important;}
::-webkit-scrollbar{width:5px;height:5px;}
::-webkit-scrollbar-track{background:var(--bg);}
::-webkit-scrollbar-thumb{background:var(--glow);border-radius:3px;}
#MainMenu,footer,header{visibility:hidden!important;}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)

PL = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
          font=dict(family="DM Sans",color="#94a3b8",size=12),
          margin=dict(t=30,b=20,l=10,r=10),
          xaxis=dict(gridcolor="rgba(99,179,237,.08)",linecolor="rgba(99,179,237,.15)"),
          yaxis=dict(gridcolor="rgba(99,179,237,.08)",linecolor="rgba(99,179,237,.15)"))
C = dict(fake="#fc8181",douteux="#f6ad55",fiable="#68d391",cyan="#63b3ed",violet="#9f7aea")
EMO = dict(joie="#f6ad55",colère="#fc8181",peur="#9f7aea",tristesse="#63b3ed",
           surprise="#f6e05e",dégoût="#68d391",neutre="#4a5568")

def card(title, content_fn):
    st.markdown(f'<div style="background:#101828;border:1px solid rgba(99,179,237,.12);border-radius:12px;padding:1rem"><div style="font-size:.72rem;color:#94a3b8;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.5rem">{title}</div>', unsafe_allow_html=True)
    content_fn()
    st.markdown('</div>', unsafe_allow_html=True)

def section(label):
    st.markdown(f'<div style="font-size:.72rem;font-weight:700;text-transform:uppercase;letter-spacing:.12em;color:#63b3ed;margin:1.5rem 0 .8rem;display:flex;align-items:center;gap:8px">{label}<div style="flex:1;height:1px;background:linear-gradient(90deg,rgba(99,179,237,.35),transparent)"></div></div>', unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def _db():
    from src.database.connection import get_session
    from src.database.repository import AnalysisRepository, PostRepository, EnergyRepository
    return get_session, PostRepository, AnalysisRepository, EnergyRepository

@st.cache_data(ttl=60, show_spinner=False)
def _data():
    try:
        from src.database.connection import get_session
        from src.database.repository import AnalysisRepository, PostRepository, EnergyRepository
        with get_session() as s:
            pc  = PostRepository(s).count()
            st2 = AnalysisRepository(s).get_stats()
            ra  = AnalysisRepository(s).get_recent(300)
            er  = EnergyRepository(s).get_all()
        rows = [{"author":a.post.author_handle if a.post else "","text":(a.post.text_content or "")[:200] if a.post else "",
                 "lang":a.post.detected_lang if a.post else "","label":a.credibility_label,
                 "score":a.credibility_score,"confidence":a.credibility_confidence,
                 "emotion":a.dominant_emotion,"vader":a.vader_compound,
                 "risk":a.linguistic_risk_score,"summary":a.explanation_summary or ""} for a in ra]
        er2 = [{"task":r.task_name,"duration":r.duration_seconds,
                "co2_g":(r.emissions_kg_co2 or 0)*1000,"wh":(r.energy_kwh or 0)*1000} for r in er]
        return pc, st2, rows, er2, None
    except Exception as e:
        return 0, {}, [], [], str(e)

# Sidebar
with st.sidebar:
    st.markdown('<div style="padding:1.2rem .5rem 1.5rem;border-bottom:1px solid rgba(99,179,237,.12);margin-bottom:1rem"><div style="font-family:\'Space Mono\',monospace;font-size:1.1rem;font-weight:700;color:#63b3ed">🛡️ THUMALIEN</div><div style="font-size:.7rem;color:#4a5568;text-transform:uppercase;letter-spacing:.1em">Fake News Intelligence v2</div></div>', unsafe_allow_html=True)
    page = st.radio("nav",["🏠  Overview","🔍  Analyze","📊  Explore","📈  Model","⚡  Energy"], label_visibility="collapsed")
    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
    st.markdown('<div style="font-size:.68rem;text-transform:uppercase;letter-spacing:.1em;color:#4a5568;padding:0 .5rem;margin-bottom:.4rem">System</div>', unsafe_allow_html=True)
    try:
        from src.database.connection import test_connection as _tc
        _tc()
        st.markdown('<div style="display:inline-flex;align-items:center;gap:6px;background:rgba(104,211,145,.1);border:1px solid rgba(104,211,145,.25);border-radius:20px;padding:3px 10px;font-size:.72rem;font-weight:600;color:#68d391"><div style="width:6px;height:6px;background:#68d391;border-radius:50%;animation:pulse 2s infinite"></div>PostgreSQL</div>', unsafe_allow_html=True)
    except Exception:
        st.markdown('<span style="color:#fc8181;font-size:.8rem">✕ DB offline</span>', unsafe_allow_html=True)

pc, stats, rows, energy_rows, db_err = _data()
df  = pd.DataFrame(rows)
dfe = pd.DataFrame(energy_rows)

# ═══ OVERVIEW ════════════════════════════════════════════════════════════════
if page == "🏠  Overview":
    st.markdown('<div style="background:linear-gradient(135deg,rgba(10,22,40,.95),rgba(12,18,32,.98));border:1px solid rgba(99,179,237,.12);border-radius:18px;padding:2.5rem 2rem;margin-bottom:2rem"><h1 style="font-size:2.2rem;font-weight:700;letter-spacing:-.03em;margin:0">Fake News <span style="background:linear-gradient(135deg,#63b3ed,#9f7aea);-webkit-background-clip:text;-webkit-text-fill-color:transparent">Intelligence</span> Platform</h1><p style="color:#94a3b8;margin:.5rem 0 0;font-size:.95rem">Pipeline NLP · DistilBERT Multilingue · Bluesky FR/EN · Green IT</p></div>', unsafe_allow_html=True)
    if db_err: st.error(f"DB : {db_err}"); st.code("python -m src.cli db-init"); st.stop()
    total_a=stats.get("total_analyzed",0); fake_c=stats.get("fake_count",0)
    dout_c=stats.get("douteux_count",0);   fiabl=stats.get("fiable_count",0); avg_s=stats.get("avg_credibility_score",0)
    c1,c2,c3,c4,c5=st.columns(5)
    c1.metric("Collectés",str(pc)); c2.metric("Analysés",str(total_a),f"{total_a/max(pc,1):.0%}")
    c3.metric("🔴 Fake",str(fake_c),f"{fake_c/max(total_a,1):.0%}",delta_color="inverse")
    c4.metric("🟡 Douteux",str(dout_c)); c5.metric("Score moy.",f"{avg_s:.1%}")
    if df.empty: st.info("Aucune donnée. Lancez : `python -m src.cli run \"fake news\"`"); st.stop()
    section("Analytics")
    cl,cr=st.columns(2)
    with cl:
        fig=go.Figure(go.Pie(values=[fake_c,dout_c,fiabl],labels=["Fake","Douteux","Fiable"],hole=0.68,
            marker=dict(colors=[C["fake"],C["douteux"],C["fiable"]],line=dict(color="#050810",width=3)),
            textinfo="none",hovertemplate="<b>%{label}</b><br>%{value} (%{percent})<extra></extra>"))
        fp=fake_c/max(total_a,1)*100
        fig.add_annotation(text=f"<b>{fp:.0f}%</b>",font=dict(size=26,color="#fc8181",family="Space Mono"),showarrow=False,x=.5,y=.55)
        fig.add_annotation(text="fake",font=dict(size=11,color="#94a3b8"),showarrow=False,x=.5,y=.38)
        fig.update_layout(**PL,height=260,showlegend=True,
            legend=dict(orientation="h",yanchor="bottom",y=-.15,xanchor="center",x=.5,bgcolor="rgba(0,0,0,0)"))
        def _do(): st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
        card("Classification Split",_do)
    with cr:
        dfs=df[df["score"].notna()].copy()
        if not dfs.empty:
            fig2=go.Figure()
            for l,col in [("fake",C["fake"]),("douteux",C["douteux"]),("fiable",C["fiable"])]:
                sub=dfs[dfs["label"]==l]["score"]
                if len(sub): fig2.add_trace(go.Histogram(x=sub,nbinsx=15,name=l.title(),marker_color=col,opacity=.75))
            fig2.add_vline(x=.5,line_dash="dash",line_color="rgba(246,173,85,.6)",line_width=1.5)
            fig2.update_layout(**PL,height=260,barmode="overlay",xaxis_title="Score",yaxis_title="Posts")
            def _do2(): st.plotly_chart(fig2,use_container_width=True,config={"displayModeBar":False})
            card("Score Distribution",_do2)
    emo_dist=stats.get("emotion_distribution",{})
    if emo_dist:
        dfe2=pd.DataFrame(list(emo_dist.items()),columns=["emotion","count"]).sort_values("count")
        cols_emo=[EMO.get(e,"#4a5568") for e in dfe2["emotion"]]
        fig3=go.Figure(go.Bar(x=dfe2["count"],y=dfe2["emotion"],orientation="h",marker_color=cols_emo,
            text=dfe2["count"],textposition="outside",textfont=dict(color="#94a3b8",size=11)))
        fig3.update_layout(**PL,height=220,margin=dict(t=10,b=20,l=10,r=60))
        section("Emotion Landscape")
        def _do3(): st.plotly_chart(fig3,use_container_width=True,config={"displayModeBar":False})
        card("",_do3)
    section("Recent Activity")
    for _,row in df.head(8).iterrows():
        bc=C.get(row["label"],"#4a5568")
        bdg={"fake":f'<span style="background:rgba(252,129,129,.12);border:1px solid rgba(252,129,129,.3);color:#fc8181;padding:2px 8px;border-radius:20px;font-size:.72rem;font-weight:600">FAKE</span>',
             "douteux":f'<span style="background:rgba(246,173,85,.12);border:1px solid rgba(246,173,85,.3);color:#f6ad55;padding:2px 8px;border-radius:20px;font-size:.72rem;font-weight:600">DOUTEUX</span>',
             "fiable":f'<span style="background:rgba(104,211,145,.12);border:1px solid rgba(104,211,145,.3);color:#68d391;padding:2px 8px;border-radius:20px;font-size:.72rem;font-weight:600">FIABLE</span>'}.get(row["label"],"")
        st.markdown(f'<div style="background:#101828;border:1px solid rgba(99,179,237,.12);border-radius:6px;padding:.9rem 1rem;margin-bottom:6px;display:flex;align-items:flex-start;gap:12px"><div style="width:3px;min-height:40px;border-radius:2px;background:{bc};flex-shrink:0"></div><div style="flex:1;min-width:0"><div style="font-size:.875rem;color:#e2e8f0;line-height:1.5">{row["text"][:120]}...</div><div style="font-size:.72rem;color:#4a5568;margin-top:4px">@{row["author"]} · {row["lang"] or "?"} · {row.get("emotion","")}</div></div><div style="display:flex;flex-direction:column;align-items:flex-end;gap:4px;flex-shrink:0">{bdg}<span style="font-family:\'Space Mono\',monospace;font-size:.8rem;color:{bc}">{row["score"]:.0%}</span></div></div>', unsafe_allow_html=True)

# ═══ ANALYZE ═════════════════════════════════════════════════════════════════
elif page == "🔍  Analyze":
    st.markdown('<h2 style="font-size:1.6rem;font-weight:700;letter-spacing:-.02em">Real-time <span style="background:linear-gradient(135deg,#63b3ed,#9f7aea);-webkit-background-clip:text;-webkit-text-fill-color:transparent">Analysis</span></h2>', unsafe_allow_html=True)
    @st.cache_resource(show_spinner=False)
    def _pipeline():
        from src.pipeline import ThumalienPipeline
        return ThumalienPipeline()
    with st.spinner("Chargement des modèles IA..."): pipeline=_pipeline()
    ci,co=st.columns([3,1])
    with ci: user_text=st.text_area("Texte du post",height=120,placeholder="Collez un post Bluesky...")
    with co:
        lang=st.selectbox("Langue",["fr","en"])
        btn=st.button("▶ Analyser",type="primary",use_container_width=True)
    with st.expander("Exemples rapides"):
        ec=st.columns(4)
        exs={"🔴 Fake FR":"URGENT !!! Le gouvernement cache la vérité ! Partagez avant censure !!!",
             "🔴 Fake EN":"BREAKING: They've been lying for decades! Share before deleted!!!",
             "🟢 Réel FR":"Rapport officiel du ministère selon les autorités sanitaires françaises.",
             "🟢 Réel EN":"Peer-reviewed study in Nature confirms treatment efficacy in phase 3."}
        for i,(lbl,txt) in enumerate(exs.items()):
            if ec[i].button(lbl,use_container_width=True): st.session_state["ex"]=txt; st.rerun()
    if "ex" in st.session_state: user_text=st.session_state.pop("ex")
    if btn and user_text.strip():
        with st.spinner("Analyse..."): result=pipeline.analyze_single(user_text)
        cred=result.get("credibility",{}); emo=result.get("emotion",{}); expl=result.get("explanation",{})
        score=cred.get("credibility_score",.5); label=cred.get("label","douteux")
        cmap={"fake":"#fc8181","douteux":"#f6ad55","fiable":"#68d391"}; color=cmap.get(label,"#94a3b8")
        lmap={"fake":"🔴 FAKE NEWS","douteux":"🟡 CONTENU SUSPECT","fiable":"🟢 FIABLE"}
        bg_map={"fake":"rgba(252,129,129,.06)","douteux":"rgba(246,173,85,.06)","fiable":"rgba(104,211,145,.06)"}
        st.markdown(f'<div style="background:{bg_map.get(label,"rgba(99,179,237,.06)")};border:1px solid {color}40;border-radius:12px;padding:1.2rem 1.5rem;margin:1.2rem 0;display:flex;align-items:center;gap:12px"><div style="font-family:\'Space Mono\',monospace;font-size:2rem;font-weight:700;color:{color}">{score:.0%}</div><div><div style="font-weight:700;font-size:1rem;color:{color}">{lmap.get(label,label)}</div><div style="font-size:.82rem;color:#94a3b8;margin-top:2px">{expl.get("summary","")}</div></div></div>', unsafe_allow_html=True)
        mc=st.columns(4)
        mc[0].metric("Crédibilité",f"{score:.1%}"); mc[1].metric("Confiance IA",f"{cred.get('confidence',0):.1%}")
        mc[2].metric("Émotion",emo.get("dominant_emotion","?")); mc[3].metric("VADER",f"{emo.get('vader_compound',0):+.3f}")
        gc,rc=st.columns(2)
        with gc:
            fg=go.Figure(go.Indicator(mode="gauge+number",value=score*100,
                number=dict(suffix="%",font=dict(size=30,color=color,family="Space Mono")),
                gauge=dict(axis=dict(range=[0,100],tickfont=dict(color="#4a5568",size=9)),
                           bar=dict(color=color,thickness=.25),bgcolor="rgba(0,0,0,0)",
                           bordercolor="rgba(99,179,237,.1)",
                           steps=[dict(range=[0,40],color="rgba(252,129,129,.1)"),
                                  dict(range=[40,65],color="rgba(246,173,85,.08)"),
                                  dict(range=[65,100],color="rgba(104,211,145,.1)")],
                           threshold=dict(line=dict(color="#f6ad55",width=2),thickness=.75,value=50))))
            fg.update_layout(**PL,height=220)
            def _gauge(): st.plotly_chart(fg,use_container_width=True,config={"displayModeBar":False})
            card("Credibility Gauge",_gauge)
        with rc:
            es=emo.get("scores",{})
            if es:
                cats=list(es.keys()); vals=list(es.values())
                fr=go.Figure(go.Scatterpolar(r=vals+[vals[0]],theta=cats+[cats[0]],fill="toself",
                    fillcolor="rgba(159,122,234,.12)",line=dict(color="#9f7aea",width=2),marker=dict(size=4,color="#9f7aea")))
                fr.update_layout(**PL,height=220,
                    polar=dict(radialaxis=dict(visible=True,range=[0,1],tickfont=dict(color="#4a5568",size=7),gridcolor="rgba(99,179,237,.1)"),
                               angularaxis=dict(tickfont=dict(color="#94a3b8",size=9),gridcolor="rgba(99,179,237,.08)"),bgcolor="rgba(0,0,0,0)"),showlegend=False)
                def _radar(): st.plotly_chart(fr,use_container_width=True,config={"displayModeBar":False})
                card("Emotion Profile",_radar)
        fs=expl.get("fake_signals",[]); cs=expl.get("credibility_signals",[])
        if fs or cs:
            sc1,sc2=st.columns(2)
            with sc1:
                st.markdown('<div style="font-size:.72rem;color:#94a3b8;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.5rem">⚠ Signaux Suspects</div>',unsafe_allow_html=True)
                for sig in fs[:4]:
                    w=sig.get("weight",0)
                    st.markdown(f'<div style="margin-bottom:8px"><div style="display:flex;justify-content:space-between;margin-bottom:3px"><span style="font-size:.8rem;color:#e2e8f0;font-weight:500">{sig["name"].replace("_"," ").title()}</span><span style="font-family:\'Space Mono\',monospace;font-size:.75rem;color:#fc8181">{w:.0%}</span></div><div style="height:3px;background:rgba(99,179,237,.1);border-radius:2px"><div style="height:100%;width:{min(w*100,100):.0f}%;background:linear-gradient(90deg,#fc8181,#f6ad55);border-radius:2px"></div></div><div style="font-size:.7rem;color:#4a5568;margin-top:2px">{sig.get("description","")}</div></div>',unsafe_allow_html=True)
            with sc2:
                st.markdown('<div style="font-size:.72rem;color:#94a3b8;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.5rem">✓ Signaux Crédibilité</div>',unsafe_allow_html=True)
                if cs:
                    for sig in cs[:4]:
                        st.markdown(f'<div style="font-size:.8rem;color:#68d391;margin-bottom:6px">✓ {sig["name"].replace("_"," ").title()}<br><span style="font-size:.7rem;color:#4a5568">{sig.get("description","")}</span></div>',unsafe_allow_html=True)
                else: st.markdown('<div style="color:#4a5568;font-size:.875rem">Aucun signal de crédibilité</div>',unsafe_allow_html=True)
    elif btn: st.warning("Veuillez saisir un texte.")

# ═══ EXPLORE ═════════════════════════════════════════════════════════════════
elif page == "📊  Explore":
    st.markdown('<h2 style="font-size:1.6rem;font-weight:700;letter-spacing:-.02em">Data <span style="background:linear-gradient(135deg,#63b3ed,#9f7aea);-webkit-background-clip:text;-webkit-text-fill-color:transparent">Explorer</span></h2>', unsafe_allow_html=True)
    if df.empty: st.info("Aucune donnée analysée."); st.stop()
    dff=df.copy()
    fc1,fc2,fc3,fc4=st.columns(4)
    with fc1: fl=st.selectbox("Label",["Tous","fake","douteux","fiable"])
    with fc2: flg=st.selectbox("Langue",["Toutes"]+sorted(df["lang"].dropna().unique().tolist()))
    with fc3: fc=st.slider("Score",0.0,1.0,(0.0,1.0),.05)
    with fc4: ft=st.text_input("Recherche","",placeholder="keyword...")
    if fl!="Tous": dff=dff[dff["label"]==fl]
    if flg!="Toutes": dff=dff[dff["lang"]==flg]
    if "score" in dff.columns: dff=dff[dff["score"].isna()|dff["score"].between(*fc)]
    if ft.strip(): dff=dff[dff["text"].fillna("").str.contains(ft,case=False)]
    st.markdown(f'<div style="font-size:.8rem;color:#63b3ed;margin:.5rem 0"><b>{len(dff)}</b> posts correspondent</div>',unsafe_allow_html=True)
    if not dff.empty:
        cc1,cc2=st.columns(2)
        with cc1:
            db2=dff[dff["score"].notna()]
            if not db2.empty and "lang" in db2.columns:
                fb=go.Figure()
                for lv,col in [("fr","#63b3ed"),("en","#9f7aea")]:
                    sub=db2[db2["lang"]==lv]["score"]
                    if len(sub): fb.add_trace(go.Box(y=sub,name=lv.upper(),marker_color=col,
                        fillcolor=f"rgba({'99,179,237' if lv=='fr' else '159,122,234'},.13)",boxmean=True))
                fb.update_layout(**PL,height=260,yaxis_title="Score")
                def _bx(): st.plotly_chart(fb,use_container_width=True,config={"displayModeBar":False})
                card("Score by Language",_bx)
        with cc2:
            de2=dff[dff["emotion"].notna()].copy()
            if not de2.empty:
                ec2=de2.groupby(["emotion","label"]).size().reset_index(name="n")
                fe=px.bar(ec2,x="emotion",y="n",color="label",barmode="group",
                    color_discrete_map={k:C[k] for k in ["fake","douteux","fiable"]},
                    labels={"emotion":"","n":"Posts","label":""})
                fe.update_layout(**PL,height=260)
                def _em(): st.plotly_chart(fe,use_container_width=True,config={"displayModeBar":False})
                card("Emotions vs Label",_em)
    sc=[c for c in ["author","lang","text","label","score","emotion","vader"] if c in dff.columns]
    ds=dff[sc].copy().head(200)
    if "score" in ds.columns: ds["score"]=ds["score"].apply(lambda x:f"{x:.1%}" if pd.notna(x) else "—")
    if "label" in ds.columns: ds["label"]=ds["label"].map({"fake":"🔴 Fake","douteux":"🟡 Douteux","fiable":"🟢 Fiable"})
    ds.columns=[c.replace("_"," ").title() for c in ds.columns]
    st.dataframe(ds,use_container_width=True,hide_index=True,height=380)
    st.download_button("⬇ Export CSV",dff.to_csv(index=False,encoding="utf-8-sig"),"thumalien_export.csv","text/csv")

# ═══ MODEL ═══════════════════════════════════════════════════════════════════
elif page == "📈  Model":
    st.markdown('<h2 style="font-size:1.6rem;font-weight:700;letter-spacing:-.02em">Model <span style="background:linear-gradient(135deg,#63b3ed,#9f7aea);-webkit-background-clip:text;-webkit-text-fill-color:transparent">Performance</span></h2>', unsafe_allow_html=True)
    from config import get_settings
    mp=get_settings().finetuned_model_path/"training_metrics.json"
    metrics={}
    if mp.exists():
        with open(mp) as f: metrics=json.load(f)
    if not metrics:
        st.markdown('<div style="background:#101828;border:1px solid rgba(99,179,237,.12);border-radius:12px;padding:2.5rem;text-align:center"><div style="font-size:2rem">🤖</div><div style="font-weight:600;color:#e2e8f0">Aucun modèle entraîné</div></div>',unsafe_allow_html=True)
        st.code("python -m src.cli train --example"); st.stop()
    mn=metrics.get("base_model","?")
    st.markdown(f'<span style="background:rgba(99,179,237,.1);border:1px solid rgba(99,179,237,.25);border-radius:20px;padding:3px 10px;font-size:.8rem;font-weight:600;color:#63b3ed;font-family:\'Space Mono\',monospace">{mn}</span>',unsafe_allow_html=True)
    st.markdown("<div style='height:.5rem'></div>",unsafe_allow_html=True)
    mc=st.columns(5)
    mc[0].metric("Accuracy",f"{metrics.get('eval_accuracy',0):.1%}")
    mc[1].metric("F1 Macro",f"{metrics.get('eval_f1_macro',0):.1%}")
    mc[2].metric("Précision",f"{metrics.get('eval_precision',0):.1%}")
    mc[3].metric("Rappel",f"{metrics.get('eval_recall',0):.1%}")
    mc[4].metric("Loss",f"{metrics.get('train_loss',0):.4f}")
    gc1,gc2=st.columns(2)
    with gc1:
        mn2=["Accuracy","F1 Macro","Précision","Rappel"]
        mv=[metrics.get(k,0) for k in ["eval_accuracy","eval_f1_macro","eval_precision","eval_recall"]]
        fb=go.Figure(go.Bar(x=mn2,y=[v*100 for v in mv],marker_color=[C["cyan"],C["violet"],"#68d391","#f6ad55"],
            text=[f"{v:.1%}" for v in mv],textposition="outside",textfont=dict(color="#94a3b8",size=11)))
        fb.update_layout(**PL,height=280,yaxis=dict(range=[0,115],title="Score (%)"))
        def _mb(): st.plotly_chart(fb,use_container_width=True,config={"displayModeBar":False})
        card("Metrics Overview",_mb)
    with gc2:
        cats=["Accuracy","F1 Macro","Précision","Rappel"]
        vals=[metrics.get(k,0) for k in ["eval_accuracy","eval_f1_macro","eval_precision","eval_recall"]]
        fr=go.Figure(go.Scatterpolar(r=vals+[vals[0]],theta=cats+[cats[0]],fill="toself",
            fillcolor="rgba(99,179,237,.1)",line=dict(color=C["cyan"],width=2),marker=dict(size=5,color=C["cyan"])))
        fr.update_layout(**PL,height=280,
            polar=dict(radialaxis=dict(visible=True,range=[0,1],tickfont=dict(color="#4a5568",size=8),gridcolor="rgba(99,179,237,.1)"),
                       angularaxis=dict(tickfont=dict(color="#94a3b8",size=10),gridcolor="rgba(99,179,237,.08)"),bgcolor="rgba(0,0,0,0)"),showlegend=False)
        def _rdr(): st.plotly_chart(fr,use_container_width=True,config={"displayModeBar":False})
        card("Radar Performance",_rdr)
    kpi=pd.DataFrame({"KPI":["F1 Macro","Accuracy","Précision","Rappel"],
        "Obtenu":[f"{metrics.get(k,0):.1%}" for k in ["eval_f1_macro","eval_accuracy","eval_precision","eval_recall"]],
        "Objectif":["≥ 70%","≥ 70%","≥ 65%","≥ 65%"],
        "Statut":["✅" if metrics.get(k,0)>=t else "🔄" for k,t in [("eval_f1_macro",.7),("eval_accuracy",.7),("eval_precision",.65),("eval_recall",.65)]]})
    section("KPI vs Objectifs"); st.dataframe(kpi,use_container_width=True,hide_index=True)

# ═══ ENERGY ══════════════════════════════════════════════════════════════════
elif page == "⚡  Energy":
    st.markdown('<h2 style="font-size:1.6rem;font-weight:700;letter-spacing:-.02em">Green IT <span style="background:linear-gradient(135deg,#68d391,#63b3ed);-webkit-background-clip:text;-webkit-text-fill-color:transparent">Dashboard</span></h2>', unsafe_allow_html=True)
    tc=dfe["co2_g"].sum() if not dfe.empty else 0; tw=dfe["wh"].sum() if not dfe.empty else 0
    tm=dfe["duration"].sum()/60 if not dfe.empty else 0; no=len(dfe)
    ec=st.columns(4)
    ec[0].metric("Opérations",no); ec[1].metric("CO₂ Total",f"{tc:.4f} g")
    ec[2].metric("Énergie",f"{tw:.4f} Wh"); ec[3].metric("Temps",f"{tm:.1f} min")
    st.markdown('<div style="background:#101828;border:1px solid rgba(104,211,145,.2);border-radius:12px;padding:1.2rem;margin-top:1rem"><div style="font-size:.72rem;text-transform:uppercase;letter-spacing:.1em;color:#68d391;font-weight:700;margin-bottom:.6rem">🌱 Green IT Commitments</div><div style="display:grid;grid-template-columns:repeat(2,1fr);gap:.5rem;font-size:.82rem;color:#94a3b8"><div>✓ DistilBERT (2× moins énergivore que BERT)</div><div>✓ Inférence CPU (mix énergétique FR propre)</div><div>✓ Cache PostgreSQL (zéro recalcul)</div><div>✓ CodeCarbon tracking sur chaque opération</div></div></div>', unsafe_allow_html=True)
    if dfe.empty: st.info("Aucune mesure. Lancez le pipeline."); st.stop()
    ec1,ec2=st.columns(2)
    with ec1:
        fd=go.Figure(go.Bar(x=dfe["task"],y=dfe["duration"],marker_color=C["cyan"],
            text=dfe["duration"].apply(lambda x:f"{x:.1f}s"),textposition="outside",textfont=dict(color="#94a3b8",size=10)))
        fd.update_layout(**PL,height=260,yaxis_title="Durée (s)",xaxis_tickangle=-20)
        def _dur(): st.plotly_chart(fd,use_container_width=True,config={"displayModeBar":False})
        card("Duration per Operation",_dur)
    with ec2:
        dc=dfe[dfe["co2_g"]>0]
        if not dc.empty:
            fc2_g=go.Figure(go.Bar(x=dc["task"],y=dc["co2_g"],marker_color=C["fiable"],
                text=dc["co2_g"].apply(lambda x:f"{x:.5f}g"),textposition="outside",textfont=dict(color="#94a3b8",size=9)))
            fc2_g.update_layout(**PL,height=260,yaxis_title="CO₂ (g)",xaxis_tickangle=-20)
            def _co2(): st.plotly_chart(fc2_g,use_container_width=True,config={"displayModeBar":False})
            card("CO₂ per Operation",_co2)
        else: st.info("Installez CodeCarbon : `pip install codecarbon`")
    st.download_button("⬇ Export",dfe.to_csv(index=False),"thumalien_energy.csv","text/csv")

st.markdown('<div style="border-top:1px solid rgba(99,179,237,.12);margin-top:3rem;padding-top:1.2rem;display:flex;justify-content:space-between;align-items:center;color:#4a5568;font-size:.75rem"><div style="font-family:\'Space Mono\',monospace;color:#63b3ed;font-weight:700">THUMALIEN v2</div><div>Mastère Big Data & IA · SUP DE VINCI 2025/2026</div><div>DistilBERT · Bluesky ATProto</div></div>', unsafe_allow_html=True)
