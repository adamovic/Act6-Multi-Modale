from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether, Preformatted
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from pathlib import Path
from xml.sax.saxutils import escape

R = Path(__file__).resolve().parents[1]
pdfmetrics.registerFont(TTFont('DejaVu', r'C:\Windows\Fonts\arial.ttf'))
pdfmetrics.registerFont(TTFont('DejaVuBold', r'C:\Windows\Fonts\arialbd.ttf'))
pdfmetrics.registerFontFamily('DejaVu',normal='DejaVu',bold='DejaVuBold',italic='DejaVu',boldItalic='DejaVuBold')
navy=colors.HexColor('#142744'); blue=colors.HexColor('#3f55bd'); pale=colors.HexColor('#eef1fa'); gray=colors.HexColor('#536176'); ink=colors.HexColor('#1c2839')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyFR',fontName='DejaVu',fontSize=10,leading=15,textColor=ink,spaceAfter=8))
styles.add(ParagraphStyle(name='TitleFR',fontName='DejaVuBold',fontSize=25,leading=32,textColor=navy,spaceAfter=16))
styles.add(ParagraphStyle(name='SectionFR',fontName='DejaVuBold',fontSize=16,leading=21,textColor=navy,spaceBefore=10,spaceAfter=11,keepWithNext=True))
styles.add(ParagraphStyle(name='SubFR',fontName='DejaVuBold',fontSize=11,leading=15,textColor=blue,spaceBefore=6,spaceAfter=6,keepWithNext=True))
styles.add(ParagraphStyle(name='SmallFR',fontName='DejaVu',fontSize=8.5,leading=12,textColor=gray,spaceAfter=6))
styles.add(ParagraphStyle(name='CellFR',fontName='DejaVu',fontSize=8.4,leading=12,textColor=ink))
styles.add(ParagraphStyle(name='CellHeadFR',fontName='DejaVuBold',fontSize=8.4,leading=12,textColor=colors.white))
styles.add(ParagraphStyle(name='CoverLabel',fontName='DejaVuBold',fontSize=10,leading=15,textColor=blue,spaceAfter=12))
styles.add(ParagraphStyle(name='CodeFR',fontName='Courier',fontSize=8.4,leading=12,leftIndent=10,spaceBefore=4,spaceAfter=10))
S=[]
def p(t,style='BodyFR'): S.append(Paragraph(t,styles[style]))
def sec(t): p(t,'SectionFR')
def sub(t): p(t,'SubFR')
def gap(h=8): S.append(Spacer(1,h))
def table(rows,widths):
 data=[[Paragraph(escape(str(x)),styles['CellHeadFR' if i==0 else 'CellFR']) for x in row] for i,row in enumerate(rows)]
 t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),navy),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,pale]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,0),0.5,navy)]));S.append(t);gap()
def new(): S.append(PageBreak())

gap(35);p('EMSI CASABLANCA  |  IA &amp; DATA','CoverLabel');gap(36)
p('Compte rendu de projet','TitleFR')
p('Fine-tuning de Qwen2.5<br/>pour la classification de tâches','TitleFR')
p('Adaptation supervisée SFT avec LoRA et génération de réponses JSON','BodyFR');gap(38)
table([['CADRE ACADÉMIQUE','INFORMATIONS'],['Étudiant','Adam ELMERABET'],['Filière et niveau','Intelligence Artificielle & Data - 5e année'],['Module','Intelligence Artificielle générative multimodale'],['Année universitaire','2026-2027']], [5.3*cm,10.3*cm]);gap(30)
p('Rapport fondé sur le code et les sorties enregistrées du projet. L’audit des données a été exécuté localement ; les résultats de fine-tuning présentés sont historiques.','SmallFR')
new();sec('1. Présentation du projet')
p('La gestion de tâches implique souvent de lire des descriptions libres avant de déterminer leur nature, leur urgence et leur caractère bloquant. Ce projet étudie l’adaptation d’un modèle de langage à cette classification structurée, à partir d’exemples annotés en français.')
p('Le modèle retenu est <b>Qwen/Qwen2.5-1.5B-Instruct</b>. Il doit produire un objet JSON contenant exactement trois champs : <b>categorie</b>, <b>priorite</b> et <b>bloquant</b>. Ces noms suivent les fichiers fournis. Le modèle prend en entrée du texte uniquement ; aucun traitement d’image ou de son n’est implémenté.')
sub('Exemple de format attendu')
S.append(Preformatted('{"categorie": "bug", "priorite": "haute", "bloquant": true}',styles['CodeFR']))
sec('2. Objectifs et démarche')
p('La démarche consiste à auditer les données, évaluer le modèle de base, réaliser un apprentissage supervisé avec LoRA, puis comparer les prédictions avant et après adaptation. L’adaptateur peut ensuite être fusionné avec le modèle de base pour faciliter le déploiement.')
p('<b>Périmètre des preuves.</b> Les données et le script d’audit ont été contrôlés sur le poste local. Les performances, la loss et la fusion rapportées plus loin proviennent des sorties déjà enregistrées dans le notebook principal ; elles n’ont pas été reproduites ici. Les poids ne sont pas présents dans le dépôt.')
sec('3. Technologies et architecture')
p('PyTorch assure les calculs ; Transformers charge Qwen et son tokenizer ; Datasets prépare les exemples ; TRL réalise le SFT ; PEFT fournit l’adaptation LoRA. Matplotlib permet de représenter les distributions et la loss.')
table([['Élément','Fonction'],['Modèle de base','Qwen2.5-1.5B-Instruct'],['Entraînement','SFTTrainer de TRL avec adaptateur LoRA PEFT'],['Données','Conversations JSONL : train.jsonl et val.jsonl'],['Évaluation','Génération déterministe puis comparaison des champs']], [5.3*cm,10.3*cm])
new();sec('4. Analyse et préparation des données')
p('Chaque ligne contient trois messages : system fixe la consigne et les valeurs autorisées ; user porte la description ; assistant fournit l’objet JSON de référence sous forme de texte. Le script d’audit vérifie les rôles, les champs, les valeurs autorisées, les doublons de descriptions normalisées et les intersections exactes entre jeux.')
table([['Contrôle','Entraînement','Validation'],['Lignes valides','24','7'],['Lignes invalides','0','0'],['Doublons de descriptions normalisées','0','0'],['Descriptions communes entre jeux','0','0']], [8*cm,3.8*cm,3.8*cm])
p('Les huit catégories sont présentes en entraînement ; la catégorie reunion est absente de la validation. Le champ bloquant est déséquilibré : 4 exemples vrais sur 24 en entraînement et 1 sur 7 en validation. Une recherche d’égalité exacte ne permet pas d’exclure des paraphrases proches.')
img=Image(str(R/'results/figures/distribution_categories.png'),width=15.3*cm,height=6.375*cm);S.append(img)
p('Figure 1 - Répartition des catégories, calculée à partir des fichiers locaux.','SmallFR')
sec('5. Protocole d’évaluation')
p('Le notebook utilise le chat template officiel du tokenizer, le même prompt pour les deux modèles et une génération déterministe (do_sample=False, 64 nouveaux tokens au maximum). Une sortie qui ne peut pas être lue comme JSON est comptée comme incorrecte pour chaque champ.')
p('La mesure historique dite « JSON valide » accepte tout objet JSON, y compris avec des clés supplémentaires : elle ne garantit donc pas le respect strict du schéma. Les métriques precision, recall, F1 et la latence ne figurent pas dans les résultats enregistrés.')
new();sec('6. Fine-tuning supervisé avec LoRA')
p('Le SFT entraîne le modèle à générer la réponse de référence à partir de la conversation. LoRA ajoute des matrices de faible rang aux couches ciblées, ce qui limite le nombre de paramètres entraînés. Le notebook transforme les messages en couples prompt / réponse, et fournit le jeu de validation au trainer pour l’évaluation et la sélection du meilleur checkpoint.')
table([['Hyperparamètre','Valeur dans le notebook'],['Rang r / alpha / dropout','16 / 32 / 0,05'],['Modules ciblés','all-linear'],['Learning rate / scheduler','2e-4 / cosine, warmup 0,1'],['Époques / batch par appareil','5 / 4'],['Accumulation / longueur maximale / seed','2 / 512 / 42'],['Paramètres entraînables historiques','18 464 768 / 1 562 179 072 (1,182 %)']], [8*cm,7.6*cm])
p('Le rang et les couches ciblées règlent le compromis entre capacité d’adaptation et coût mémoire. L’accumulation de gradients augmente le batch effectif sans stocker simultanément toutes les activations. Ces choix restent à ajuster aux ressources GPU disponibles.')
sub('LoRA et QLoRA')
p('LoRA adapte un modèle en apprenant un petit nombre de paramètres. QLoRA associe cette approche à la quantification du modèle de base pour réduire la mémoire nécessaire. Le notebook fourni utilise LoRA ; il ne configure pas QLoRA.')
sec('7. Sauvegarde, rechargement et fusion')
p('Le notebook sauvegarde l’adaptateur et le tokenizer, recharge le modèle de base avec PeftModel, puis utilise merge_and_unload() pour fusionner les poids. Les sorties historiques rapportent les mêmes scores arrondis pour l’adaptateur et le modèle fusionné, sans établir l’égalité exacte des logits. Les fichiers générés ne sont pas disponibles dans ce dépôt.')
new();sec('8. Résultats historiques')
p('Le tableau reprend les sorties sauvegardées de finetune_classification.ipynb pour les sept exemples de validation. Les pourcentages sont ceux, arrondis, affichés par le notebook ; il ne s’agit pas d’une nouvelle exécution.')
table([['Métrique','Base','LoRA','Évolution'],['Accuracy catégorie','14 %','86 %','+72 points'],['Accuracy priorité','29 %','71 %','+42 points'],['Accuracy bloquant','14 %','71 %','+57 points'],['Correspondance des trois champs','0 %','57 %','+57 points'],['JSON analysable comme objet','29 %','100 %','+71 points'],['Precision / recall / F1','Non mesurés','Non mesurés','-'],['Temps moyen d’inférence','Non mesuré','Non mesuré','-']], [7*cm,2.5*cm,2.5*cm,3.6*cm])
p('Les résultats enregistrés suggèrent une amélioration sur ce petit échantillon. Une partie de l’écart de format provient de réponses du modèle de base entourées de balises Markdown, rejetées par json.loads. Une seule observation représente environ 14 points de pourcentage ; les résultats sont donc très sensibles à chaque exemple.')
p('Le même jeu de validation sert au choix du checkpoint : il ne constitue pas un test final indépendant. Les matrices de confusion, les prédictions complètes persistées et les graphiques comparatifs nécessaires à une analyse approfondie ne sont pas disponibles.')
sub('Évolution historique de la loss')
p('La loss de validation passe de 0,1373 à la première époque à 0,0455 à la troisième, puis à 0,0499 à la cinquième. Le notebook retient le meilleur checkpoint selon cette loss. L’échantillon de validation est trop petit pour conclure solidement sur la généralisation.')
new();sec('9. Démonstration et analyse d’erreur')
p('Une sortie historique du modèle fusionné classe « Planifier la revue de code de vendredi avec l’équipe » comme suit :')
S.append(Preformatted('{"categorie": "bug", "priorite": "moyenne", "bloquant": false}',styles['CodeFR']))
p('Le format est exploitable, mais la catégorie peut être contestée pour une tâche de planification. Cet exemple rappelle qu’un JSON valide ne suffit pas à garantir la pertinence de la classification et qu’une validation humaine reste nécessaire.')
sec('10. Reproduction de l’expérience')
p('Un environnement Python 3.11, un GPU CUDA disposant de mémoire suffisante, un accès à Hugging Face et de l’espace disque sont recommandés. Les versions des dépendances ne sont pas verrouillées : leur compatibilité doit être vérifiée avant une nouvelle exécution.')
S.append(Preformatted('python -m venv .venv\n# Windows : .\\.venv\\Scripts\\Activate.ps1\npython -m pip install torch transformers datasets peft trl accelerate matplotlib jupyter\npython src/audit_data.py\njupyter notebook finetune_classification.ipynb',styles['CodeFR']))
p('Dans Colab, activer un GPU et déposer train.jsonl et val.jsonl à la racine de la session, puis exécuter les cellules dans l’ordre. Réduire le batch si nécessaire. L’entraînement peut produire checkpoints/, adaptateur/ et modele_fusionne/ ; les poids sont exclus de Git.')
sec('11. Difficultés, limites et perspectives')
p('Le poste d’audit utilisait Python 3.14 et PyTorch CPU sans CUDA ; datasets, PEFT et TRL n’y étaient pas installés. L’entraînement et la fusion n’ont pas été relancés. Les sorties historiques n’ont pas été validées par une nouvelle exécution et aucune capture d’écran de ces étapes n’a été produite.')
p('Les prochaines étapes sont de constituer un jeu de test indépendant plus large, équilibré et représentatif ; sauvegarder toutes les prédictions ; calculer F1, precision, recall, latence et matrices de confusion ; contrôler strictement clés, types et valeurs JSON ; et figer les versions des bibliothèques.')
sec('12. Conclusion')
p('Le projet illustre une chaîne complète de classification structurée avec un modèle de langage et LoRA. Les résultats historiques sont encourageants sur les sept exemples disponibles, mais la taille du jeu et son utilisation pour sélectionner le checkpoint empêchent d’en déduire une performance générale fiable.')
p('Sources internes : notebooks et fichiers JSONL du dépôt ; results/data_audit.json et graphique produits par src/audit_data.py. Dépôt : github.com/adamovic/Act6-Multi-Modale','SmallFR')

def footer(c,doc):
 c.saveState();w,h=A4;c.setStrokeColor(colors.HexColor('#d9deeb'));c.line(2*cm,1.55*cm,w-2*cm,1.55*cm);c.setFont('DejaVu',8);c.setFillColor(gray);c.drawString(2*cm,1.15*cm,'EMSI  |  Compte rendu - Fine-tuning LoRA');c.drawRightString(w-2*cm,1.15*cm,str(doc.page));c.restoreState()
output=R/'output/pdf/Compte_rendu_Fine_tuning_LoRA.pdf'
doc=SimpleDocTemplate(str(output),pagesize=A4,leftMargin=2*cm,rightMargin=2*cm,topMargin=1.8*cm,bottomMargin=2*cm,title='Compte rendu - Fine-tuning Qwen2.5 avec LoRA',author='Adam ELMERABET')
doc.build(S,onFirstPage=footer,onLaterPages=footer)
print(output)
