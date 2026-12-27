"""Build static homepage presentations from reviewed editorial JSON. No dependencies."""
import json,re
from pathlib import Path
from html import escape
ROOT=Path(__file__).resolve().parents[1]
D=json.loads((ROOT/'_research/research-decks.json').read_text())
M=json.loads((ROOT/'_research/research-summaries.json').read_text())
GROUPS=[('UniAudio series', ['uniaudio', 'uniaudio15', 'uniaudio2']), ('Text-to-audio series', ['diffsound', 'make-an-audio']), ('Audio Tokenizer series', ['hifi-codec', 'almtokenizer', 'reasoningcodec']), ('Speech generative models', ['instructtts', 'simplespeech', 'simplespeech2']), ('Omni models', ['longcat-omni', 'omni-autothink'])]
ORDER=[k for _,keys in GROUPS for k in keys]+["heartmula"]
def deck(key):
 name,sub,slides=D[key];count=len(slides);content=''
 for n,(label,title,lead,body,foot) in enumerate(slides):
  content+=f'<section class="research-slide" id="{key}-slide-{n+1}" aria-label="{n+1} of {count}: {escape(label)}"><p class="deck-kicker">{escape(name.upper())} / {escape(label.upper())}</p><h4>{escape(title)}</h4><p class="deck-lead">{escape(lead)}</p><div class="deck-body">{body}</div><footer class="deck-source">{foot}</footer></section>\n'
 buttons=''.join(f'<button type="button" data-page="{n}" aria-controls="{key}-slide-{n+1}">{n+1:02d} <span>{escape(s[0])}</span></button>' for n,s in enumerate(slides))
 return f'<div class="research-deck" data-deck="{key}" role="region" aria-label="{escape(name)} research presentation" tabindex="0"><div class="deck-top"><span>RESEARCH EXPLAINED</span><span>{count} slides · explore at your pace</span></div><div class="deck-pages">{content}</div><div class="deck-controls" hidden><div class="deck-tabs" aria-label="Choose a slide">{buttons}</div><div class="deck-arrows"><button type="button" data-step="-1" aria-label="Previous slide">←</button><span class="deck-counter" aria-live="polite" aria-atomic="true">1 / {count}</span><button type="button" data-step="1" aria-label="Next slide">→</button></div></div></div>'
def article(key,gallery=False):
 name,subtitle,slides=D[key];m=M[key]
 opening=f'<article id="{key}" class="research-story"><div class="story-copy"><p class="story-meta">{escape(m["date"])}</p><h3>{escape(name)}</h3><p class="story-subtitle">{escape(subtitle)}</p><p class="story-intro">{escape(m["intro"])}</p><p class="story-meaning">{escape(m["meaning"])}</p><div class="work-links"><a href="{m["paper"]}">Paper ↗</a>'
 if not gallery:opening+=f'<a href="presentations.html#{key}">Open presentation ↗</a>'
 opening+='</div></div>'
 if gallery:return opening+deck(key)+'</article>\n'
 return opening+f'<details class="story-details"><summary>Explore the idea <span>Problem · method · evidence · significance</span></summary>{deck(key)}</details></article>\n'
nav=''.join(f'<a href="#{k}">{escape(D[k][0])}</a>' for k in ORDER)
header='<header class="site-header"><div class="nav-wrap"><a class="wordmark" href="index.html">Dongchao Yang</a><button class="menu-toggle" aria-label="Open navigation" aria-expanded="false" aria-controls="main-nav">Menu</button><nav id="main-nav" aria-label="Main navigation"><a href="index.html#framework">Framework</a><a href="index.html#selected">Selected Work</a><a href="research.html">PhD Story</a><a href="publications.html">Publications</a><a href="/blog/">Blog ↗</a></nav></div></header>'
gallery='<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Research Explainers — Dongchao Yang</title><link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&display=swap" rel="stylesheet"><link rel="stylesheet" href="style.css?v=202626"><link rel="stylesheet" href="research-decks.css"><link rel="stylesheet" href="research-stories.css"><script src="research-decks.js" defer></script><script src="app.js?v=202614" defer></script></head><body><a class="skip-link" href="#main">Skip to content</a>'+header+'<main id="main" class="container presentation-gallery"><a class="back-link" href="index.html">← Back to home</a><p class="eyebrow">VISUAL EXPLAINERS · 14 PROJECTS</p><h1>Research, explained.</h1><p>Fourteen four-slide explainers covering the problem, method, evidence, and role of each work in the broader framework.</p><nav class="gallery-nav" aria-label="Presentations">'+nav+'</nav>'+''.join('<section class="gallery-group"><h2>'+escape(g)+'</h2>'+''.join(article(k,True) for k in keys)+'</section>' for g,keys in GROUPS)+'<section class="gallery-group"><h2>Research in practice</h2>'+article('heartmula',True)+'</section></main><footer class="site-footer container"><span>© 2026 Dongchao Yang</span><span>Represent · Unify · Reconstruct · Interact</span><a href="#main">Back to top ↑</a></footer></body></html>\n'
(ROOT/'presentations.html').write_text(gallery)
print(f'Built {len(ORDER)} research presentations and {sum(len(D[k][2]) for k in ORDER)} slides in presentations.html.')
