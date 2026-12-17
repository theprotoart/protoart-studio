// 🌐 Languages: the app's words in Spanish, French, German, Portuguese, Italian, Japanese, Chinese and Korean, as well
// as English. By default the Mac's own language (when it's one of these; else English); picked in the 🌐 menu in the
// settings row, kept on this Mac.
//
// How: the page is English; a watcher looks at text as it appears and puts the translation in place of the words it
// knows, keeping what's around them (an emoji in front, "▾" or "…" after). Placeholders and short tooltips too. Typed
// text (prompts, names) is never touched: only the app's own labels. Words without a translation stay in English,
// so the dictionary can grow a little at a time.
(function () {
  const LANGS = {
    en: "English", es: "Español", fr: "Français", de: "Deutsch", pt: "Português", it: "Italiano", ja: "日本語", zh: "中文", ko: "한국어",
  };
  // English -> [es, fr, de, pt, it, ja, zh, ko]
  const T = {
    // the top bar and tabs
    "Home": ["Inicio", "Accueil", "Start", "Início", "Home", "ホーム", "主页", "홈"],
    "Create": ["Crear", "Créer", "Erstellen", "Criar", "Crea", "作成", "创作", "만들기"],
    "Image to image": ["Imagen a imagen", "Image vers image", "Bild zu Bild", "Imagem para imagem", "Da immagine a immagine", "画像から画像", "图生图", "이미지 투 이미지"],
    "Chain": ["Cadena", "Chaîne", "Kette", "Cadeia", "Catena", "チェーン", "链", "체인"],
    "Video": ["Vídeo", "Vidéo", "Video", "Vídeo", "Video", "動画", "视频", "비디오"],
    "Tools": ["Herramientas", "Outils", "Werkzeuge", "Ferramentas", "Strumenti", "ツール", "工具", "도구"],
    "Library": ["Biblioteca", "Bibliothèque", "Bibliothek", "Biblioteca", "Libreria", "ライブラリ", "图库", "라이브러리"],
    "More": ["Más", "Plus", "Mehr", "Mais", "Altro", "その他", "更多", "더 보기"],
    "Power": ["Encendido", "Marche", "Strom", "Ligado", "Accensione", "電源", "电源", "전원"],
    "Busy": ["Ocupado", "Occupé", "Beschäftigt", "Ocupado", "Occupato", "処理中", "忙碌", "작업 중"],
    "Fault": ["Fallo", "Erreur", "Fehler", "Falha", "Errore", "エラー", "故障", "오류"],
    "Tips": ["Ayuda", "Astuces", "Tipps", "Dicas", "Suggerimenti", "ヒント", "提示", "팁"],
    "Time left": ["Tiempo restante", "Temps restant", "Restzeit", "Tempo restante", "Tempo rimanente", "残り時間", "剩余时间", "남은 시간"],
    "Queue": ["Cola", "File", "Warteschlange", "Fila", "Coda", "キュー", "队列", "대기열"],
    "Model": ["Modelo", "Modèle", "Modell", "Modelo", "Modello", "モデル", "模型", "모델"],
    "Models": ["Modelos", "Modèles", "Modelle", "Modelos", "Modelli", "モデル", "模型", "모델"],
    "Preset": ["Preajuste", "Préréglage", "Voreinstellung", "Predefinição", "Preimpostazione", "プリセット", "预设", "프리셋"],
    "Settings": ["Ajustes", "Réglages", "Einstellungen", "Configurações", "Impostazioni", "設定", "设置", "설정"],
    "What's new": ["Novedades", "Nouveautés", "Neuigkeiten", "Novidades", "Novità", "新機能", "新功能", "새 기능"],
    "How to": ["Cómo se hace", "Mode d'emploi", "Anleitung", "Como fazer", "Come fare", "使い方", "使用方法", "사용법"],
    "Language": ["Idioma", "Langue", "Sprache", "Idioma", "Lingua", "言語", "语言", "언어"],
    "Light": ["Claro", "Clair", "Hell", "Claro", "Chiaro", "ライト", "浅色", "라이트"],
    "Dark": ["Oscuro", "Sombre", "Dunkel", "Escuro", "Scuro", "ダーク", "深色", "다크"],
    // everyday buttons
    "Generate": ["Generar", "Générer", "Generieren", "Gerar", "Genera", "生成", "生成", "생성"],
    "Cancel": ["Cancelar", "Annuler", "Abbrechen", "Cancelar", "Annulla", "キャンセル", "取消", "취소"],
    "Close": ["Cerrar", "Fermer", "Schließen", "Fechar", "Chiudi", "閉じる", "关闭", "닫기"],
    "Save": ["Guardar", "Enregistrer", "Speichern", "Salvar", "Salva", "保存", "保存", "저장"],
    "Save…": ["Guardar…", "Enregistrer…", "Speichern…", "Salvar…", "Salva…", "保存…", "保存…", "저장…"],
    "Stop": ["Detener", "Arrêter", "Stopp", "Parar", "Ferma", "停止", "停止", "정지"],
    "Stop all": ["Detener todo", "Tout arrêter", "Alle stoppen", "Parar tudo", "Ferma tutto", "すべて停止", "全部停止", "모두 정지"],
    "Remove": ["Quitar", "Retirer", "Entfernen", "Remover", "Rimuovi", "削除", "移除", "제거"],
    "remove": ["quitar", "retirer", "entfernen", "remover", "rimuovi", "削除", "移除", "제거"],
    "Delete selected": ["Borrar seleccionadas", "Supprimer la sélection", "Auswahl löschen", "Apagar selecionadas", "Elimina selezionate", "選択を削除", "删除所选", "선택 항목 삭제"],
    "Done": ["Listo", "Terminé", "Fertig", "Concluído", "Fatto", "完了", "完成", "완료"],
    "Add": ["Añadir", "Ajouter", "Hinzufügen", "Adicionar", "Aggiungi", "追加", "添加", "추가"],
    "Clear": ["Borrar", "Effacer", "Leeren", "Limpar", "Cancella", "クリア", "清除", "지우기"],
    "clear": ["borrar", "effacer", "leeren", "limpar", "cancella", "クリア", "清除", "지우기"],
    "clear all": ["borrar todo", "tout effacer", "alles leeren", "limpar tudo", "cancella tutto", "すべてクリア", "全部清除", "모두 지우기"],
    "Reset": ["Restablecer", "Réinitialiser", "Zurücksetzen", "Redefinir", "Reimposta", "リセット", "重置", "초기화"],
    "reset": ["restablecer", "réinitialiser", "zurücksetzen", "redefinir", "reimposta", "リセット", "重置", "초기화"],
    "Reset all": ["Restablecer todo", "Tout réinitialiser", "Alles zurücksetzen", "Redefinir tudo", "Reimposta tutto", "すべてリセット", "全部重置", "모두 초기화"],
    "Undo": ["Deshacer", "Annuler", "Rückgängig", "Desfazer", "Annulla", "元に戻す", "撤销", "실행 취소"],
    "undo": ["deshacer", "annuler", "rückgängig", "desfazer", "annulla", "元に戻す", "撤销", "실행 취소"],
    "Redo": ["Rehacer", "Rétablir", "Wiederholen", "Refazer", "Ripeti", "やり直す", "重做", "다시 실행"],
    "Refresh": ["Actualizar", "Actualiser", "Aktualisieren", "Atualizar", "Aggiorna", "更新", "刷新", "새로 고침"],
    "Show in Finder": ["Mostrar en Finder", "Afficher dans le Finder", "Im Finder zeigen", "Mostrar no Finder", "Mostra nel Finder", "Finderで表示", "在访达中显示", "Finder에서 보기"],
    "optional": ["opcional", "facultatif", "optional", "opcional", "facoltativo", "任意", "可选", "선택 사항"],
    "Accept": ["Aceptar", "Accepter", "Akzeptieren", "Aceitar", "Accetta", "同意する", "接受", "동의"],
    "Not now": ["Ahora no", "Pas maintenant", "Nicht jetzt", "Agora não", "Non ora", "今はしない", "以后再说", "나중에"],
    "Select": ["Seleccionar", "Sélectionner", "Auswählen", "Selecionar", "Seleziona", "選択", "选择", "선택"],
    "Duplicate": ["Duplicar", "Dupliquer", "Duplizieren", "Duplicar", "Duplica", "複製", "复制", "복제"],
    "Automatic": ["Automático", "Automatique", "Automatisch", "Automático", "Automatico", "自動", "自动", "자동"],
    "Auto": ["Auto", "Auto", "Auto", "Auto", "Auto", "自動", "自动", "자동"],
    "Basic": ["Básico", "Simple", "Einfach", "Básico", "Base", "ベーシック", "基础", "기본"],
    "Advanced": ["Avanzado", "Avancé", "Erweitert", "Avançado", "Avanzato", "詳細", "高级", "고급"],
    "Privacy": ["Privacidad", "Confidentialité", "Datenschutz", "Privacidade", "Privacy", "プライバシー", "隐私", "개인 정보"],
    "none": ["ninguno", "aucun", "keine", "nenhum", "nessuno", "なし", "无", "없음"],
    "random": ["aleatoria", "aléatoire", "zufällig", "aleatória", "casuale", "ランダム", "随机", "무작위"],
    "Choose a picture…": ["Elegir una imagen…", "Choisir une image…", "Bild wählen…", "Escolher uma imagem…", "Scegli un'immagine…", "画像を選択…", "选择图片…", "이미지 선택…"],
    "Pick a picture…": ["Elegir una imagen…", "Choisir une image…", "Bild wählen…", "Escolher uma imagem…", "Scegli un'immagine…", "画像を選択…", "选择图片…", "이미지 선택…"],
    "From the Library…": ["De la biblioteca…", "Depuis la bibliothèque…", "Aus der Bibliothek…", "Da biblioteca…", "Dalla libreria…", "ライブラリから…", "从图库…", "라이브러리에서…"],
    "Drop a picture here": ["Suelta una imagen aquí", "Déposez une image ici", "Bild hier ablegen", "Solte uma imagem aqui", "Trascina qui un'immagine", "ここに画像をドロップ", "将图片拖到这里", "여기에 이미지를 놓으세요"],
    "drop or click": ["suelta o haz clic", "déposez ou cliquez", "ablegen oder klicken", "solte ou clique", "trascina o fai clic", "ドロップまたはクリック", "拖放或点击", "놓거나 클릭"],
    // Create
    "Prompt": ["Prompt", "Prompt", "Prompt", "Prompt", "Prompt", "プロンプト", "提示词", "프롬프트"],
    "Negative prompt": ["Prompt negativo", "Prompt négatif", "Negativer Prompt", "Prompt negativo", "Prompt negativo", "ネガティブプロンプト", "反向提示词", "네거티브 프롬프트"],
    "Size": ["Tamaño", "Taille", "Größe", "Tamanho", "Dimensione", "サイズ", "尺寸", "크기"],
    "Steps": ["Pasos", "Étapes", "Schritte", "Passos", "Passi", "ステップ", "步数", "스텝"],
    "Seed": ["Semilla", "Graine", "Seed", "Semente", "Seed", "シード", "种子", "시드"],
    "Sampler": ["Muestreador", "Échantillonneur", "Sampler", "Amostrador", "Campionatore", "サンプラー", "采样器", "샘플러"],
    "Strength": ["Intensidad", "Intensité", "Stärke", "Intensidade", "Intensità", "強さ", "强度", "강도"],
    "Style": ["Estilo", "Style", "Stil", "Estilo", "Stile", "スタイル", "风格", "스타일"],
    "Styles": ["Estilos", "Styles", "Stile", "Estilos", "Stili", "スタイル", "风格", "스타일"],
    "Speed": ["Velocidad", "Vitesse", "Tempo", "Velocidade", "Velocità", "速度", "速度", "속도"],
    "Quality": ["Calidad", "Qualité", "Qualität", "Qualidade", "Qualità", "品質", "质量", "품질"],
    "Extras": ["Extras", "Extras", "Extras", "Extras", "Extra", "追加機能", "附加", "추가 기능"],
    "Regions": ["Regiones", "Régions", "Bereiche", "Regiões", "Regioni", "領域", "区域", "영역"],
    "Saved": ["Guardados", "Enregistrés", "Gespeichert", "Salvos", "Salvati", "保存済み", "已保存", "저장됨"],
    "From image": ["Desde imagen", "Depuis une image", "Aus Bild", "Da imagem", "Da immagine", "画像から", "从图片", "이미지에서"],
    "Real photo": ["Foto real", "Vraie photo", "Echtes Foto", "Foto real", "Foto reale", "リアルな写真", "真实照片", "실사 사진"],
    "Compare settings": ["Comparar ajustes", "Comparer les réglages", "Einstellungen vergleichen", "Comparar configurações", "Confronta impostazioni", "設定を比較", "比较设置", "설정 비교"],
    "Test a LoRA": ["Probar un LoRA", "Tester un LoRA", "Ein LoRA testen", "Testar um LoRA", "Prova un LoRA", "LoRAを試す", "测试 LoRA", "LoRA 테스트"],
    "Restore faces": ["Restaurar caras", "Restaurer les visages", "Gesichter wiederherstellen", "Restaurar rostos", "Ripristina volti", "顔を修復", "修复面部", "얼굴 복원"],
    "Use these settings": ["Usar estos ajustes", "Utiliser ces réglages", "Diese Einstellungen nutzen", "Usar estas configurações", "Usa queste impostazioni", "この設定を使う", "使用这些设置", "이 설정 사용"],
    "Balanced": ["Equilibrado", "Équilibré", "Ausgewogen", "Equilibrado", "Bilanciato", "バランス", "均衡", "균형"],
    "Best": ["Mejor", "Meilleur", "Beste", "Melhor", "Migliore", "最高", "最佳", "최고"],
    "Fast": ["Rápido", "Rapide", "Schnell", "Rápido", "Veloce", "高速", "快速", "빠름"],
    "Turbo": ["Turbo", "Turbo", "Turbo", "Turbo", "Turbo", "ターボ", "极速", "터보"],
    // Image to image
    "Edit with words": ["Editar con palabras", "Modifier avec des mots", "Mit Worten bearbeiten", "Editar com palavras", "Modifica con le parole", "言葉で編集", "用文字编辑", "말로 편집"],
    "Send to Image to image": ["Enviar a Imagen a imagen", "Envoyer vers Image vers image", "An Bild zu Bild senden", "Enviar para Imagem para imagem", "Invia a Da immagine a immagine", "画像から画像へ送る", "发送到图生图", "이미지 투 이미지로 보내기"],
    "Use it in Create": ["Usar en Crear", "Utiliser dans Créer", "In Erstellen verwenden", "Usar em Criar", "Usa in Crea", "作成で使う", "在创作中使用", "만들기에서 사용"],
    "How much to change": ["Cuánto cambiar", "Combien changer", "Wie stark ändern", "Quanto mudar", "Quanto cambiare", "変える量", "改变程度", "변경 정도"],
    "Original": ["Original", "Original", "Original", "Original", "Originale", "元の画像", "原图", "원본"],
    "Result": ["Resultado", "Résultat", "Ergebnis", "Resultado", "Risultato", "結果", "结果", "결과"],
    "Before": ["Antes", "Avant", "Vorher", "Antes", "Prima", "前", "之前", "전"],
    "After": ["Después", "Après", "Nachher", "Depois", "Dopo", "後", "之后", "후"],
    "Before / after": ["Antes / después", "Avant / après", "Vorher / nachher", "Antes / depois", "Prima / dopo", "前 / 後", "前 / 后", "전 / 후"],
    "Areas": ["Zonas", "Zones", "Bereiche", "Áreas", "Aree", "エリア", "区域", "영역"],
    "Add the selection as an area": ["Añadir la selección como zona", "Ajouter la sélection comme zone", "Auswahl als Bereich hinzufügen", "Adicionar a seleção como área", "Aggiungi la selezione come area", "選択範囲をエリアに追加", "将选区添加为区域", "선택 영역을 영역으로 추가"],
    "Brush": ["Pincel", "Pinceau", "Pinsel", "Pincel", "Pennello", "ブラシ", "画笔", "브러시"],
    "brush": ["pincel", "pinceau", "Pinsel", "pincel", "pennello", "ブラシ", "画笔", "브러시"],
    "Erase": ["Borrar", "Gomme", "Radieren", "Apagar", "Gomma", "消去", "擦除", "지우개"],
    "Paint": ["Pintar", "Peindre", "Malen", "Pintar", "Dipingi", "ペイント", "涂抹", "칠하기"],
    "Object": ["Objeto", "Objet", "Objekt", "Objeto", "Oggetto", "オブジェクト", "对象", "객체"],
    "Subject": ["Sujeto", "Sujet", "Motiv", "Assunto", "Soggetto", "被写体", "主体", "피사체"],
    "Words": ["Palabras", "Mots", "Wörter", "Palavras", "Parole", "言葉", "文字", "단어"],
    "Invert": ["Invertir", "Inverser", "Umkehren", "Inverter", "Inverti", "反転", "反选", "반전"],
    "Expand": ["Expandir", "Étendre", "Erweitern", "Expandir", "Espandi", "拡張", "扩展", "확장"],
    "Contract": ["Contraer", "Contracter", "Verkleinern", "Contrair", "Contrai", "縮小", "收缩", "축소"],
    "Feather": ["Difuminar", "Adoucir", "Weiche Kante", "Suavizar", "Sfuma", "ぼかし", "羽化", "페더"],
    "Subtract": ["Restar", "Soustraire", "Abziehen", "Subtrair", "Sottrai", "減算", "减去", "빼기"],
    "Clear selection": ["Borrar selección", "Effacer la sélection", "Auswahl aufheben", "Limpar seleção", "Cancella selezione", "選択を解除", "清除选区", "선택 해제"],
    "Undo heal": ["Deshacer corrección", "Annuler la correction", "Reparatur rückgängig", "Desfazer correção", "Annulla correzione", "修復を元に戻す", "撤销修复", "복구 취소"],
    "Threshold": ["Umbral", "Seuil", "Schwelle", "Limiar", "Soglia", "しきい値", "阈值", "임계값"],
    "tolerance": ["tolerancia", "tolérance", "Toleranz", "tolerância", "tolleranza", "許容値", "容差", "허용 오차"],
    "Opacity": ["Opacidad", "Opacité", "Deckkraft", "Opacidade", "Opacità", "不透明度", "不透明度", "불투명도"],
    "Amount": ["Cantidad", "Quantité", "Stärke", "Quantidade", "Quantità", "量", "数量", "양"],
    "Contrast": ["Contraste", "Contraste", "Kontrast", "Contraste", "Contrasto", "コントラスト", "对比度", "대비"],
    "Colour": ["Color", "Couleur", "Farbe", "Cor", "Colore", "色", "颜色", "색상"],
    "Colours": ["Colores", "Couleurs", "Farben", "Cores", "Colori", "色", "颜色", "색상"],
    "Shape": ["Forma", "Forme", "Form", "Forma", "Forma", "形", "形状", "모양"],
    "Background": ["Fondo", "Arrière-plan", "Hintergrund", "Fundo", "Sfondo", "背景", "背景", "배경"],
    "Layout": ["Diseño", "Disposition", "Anordnung", "Layout", "Layout", "レイアウト", "布局", "레이아웃"],
    "Columns": ["Columnas", "Colonnes", "Spalten", "Colunas", "Colonne", "列", "列", "열"],
    "Rows": ["Filas", "Lignes", "Zeilen", "Linhas", "Righe", "行", "行", "행"],
    "Grid": ["Cuadrícula", "Grille", "Raster", "Grade", "Griglia", "グリッド", "网格", "격자"],
    "Fit": ["Ajustar", "Ajuster", "Einpassen", "Ajustar", "Adatta", "フィット", "适应", "맞춤"],
    "Fill": ["Rellenar", "Remplir", "Füllen", "Preencher", "Riempi", "塗りつぶし", "填充", "채우기"],
    "Scale": ["Escala", "Échelle", "Skalierung", "Escala", "Scala", "拡大率", "缩放", "배율"],
    "Blur": ["Desenfoque", "Flou", "Unschärfe", "Desfoque", "Sfocatura", "ぼかし", "模糊", "흐림"],
    "Depth": ["Profundidad", "Profondeur", "Tiefe", "Profundidade", "Profondità", "深度", "深度", "깊이"],
    "Detail": ["Detalle", "Détail", "Details", "Detalhe", "Dettaglio", "ディテール", "细节", "디테일"],
    "Enhance": ["Mejorar", "Améliorer", "Verbessern", "Melhorar", "Migliora", "高画質化", "增强", "향상"],
    "Relight": ["Reiluminar", "Rééclairer", "Neu beleuchten", "Reiluminar", "Reilluminare", "ライティング変更", "重新打光", "조명 변경"],
    "Gradient map": ["Mapa de degradado", "Carte de dégradé", "Verlaufsumsetzung", "Mapa de gradiente", "Mappa sfumatura", "グラデーションマップ", "渐变映射", "그라디언트 맵"],
    "Blending mode": ["Modo de fusión", "Mode de fusion", "Füllmethode", "Modo de mesclagem", "Metodo di fusione", "描画モード", "混合模式", "혼합 모드"],
    "Blend": ["Fusión", "Fusion", "Mischen", "Mesclar", "Fusione", "ブレンド", "混合", "혼합"],
    "Multiply": ["Multiplicar", "Produit", "Multiplizieren", "Multiplicação", "Moltiplica", "乗算", "正片叠底", "곱하기"],
    "Normal": ["Normal", "Normal", "Normal", "Normal", "Normale", "通常", "正常", "표준"],
    "Soft light": ["Luz suave", "Lumière douce", "Weiches Licht", "Luz suave", "Luce soffusa", "ソフトライト", "柔光", "소프트 라이트"],
    "Overlay": ["Superponer", "Incrustation", "Ineinanderkopieren", "Sobrepor", "Sovrapponi", "オーバーレイ", "叠加", "오버레이"],
    "Texture": ["Textura", "Texture", "Textur", "Textura", "Texture", "テクスチャ", "纹理", "질감"],
    "Wrap": ["Envolver", "Envelopper", "Verformen", "Envolver", "Avvolgi", "ラップ", "包裹", "감싸기"],
    "Flat": ["Plano", "Plat", "Flach", "Plano", "Piatto", "フラット", "平面", "평면"],
    "Light & shade": ["Luz y sombra", "Lumière et ombre", "Licht und Schatten", "Luz e sombra", "Luci e ombre", "光と影", "光影", "명암"],
    "Colour layer": ["Capa de color", "Calque de couleur", "Farbebene", "Camada de cor", "Livello colore", "カラーレイヤー", "颜色图层", "색상 레이어"],
    "Blend if · underlying layer": ["Fusionar si · capa subyacente", "Fusion si · calque sous-jacent", "Farbbereich · darunter liegende Ebene", "Mesclar se · camada subjacente", "Fondi se · livello sottostante", "ブレンド条件 · 下になっているレイヤー", "混合颜色带 · 下一图层", "혼합 조건 · 아래 레이어"],
    "Print area": ["Zona de impresión", "Zone d'impression", "Druckbereich", "Área de impressão", "Area di stampa", "プリント範囲", "印刷区域", "인쇄 영역"],
    "Crop": ["Recortar", "Recadrer", "Zuschneiden", "Cortar", "Ritaglia", "切り抜き", "裁剪", "자르기"],
    "Adjust": ["Ajustar", "Ajuster", "Anpassen", "Ajustar", "Regola", "調整", "调整", "조정"],
    "Live preview": ["Vista previa en vivo", "Aperçu en direct", "Live-Vorschau", "Pré-visualização ao vivo", "Anteprima dal vivo", "ライブプレビュー", "实时预览", "실시간 미리 보기"],
    "View in 3D": ["Ver en 3D", "Voir en 3D", "In 3D ansehen", "Ver em 3D", "Vedi in 3D", "3Dで見る", "以 3D 查看", "3D로 보기"],
    // Chain
    "Templates": ["Plantillas", "Modèles", "Vorlagen", "Modelos", "Modelli", "テンプレート", "模板", "템플릿"],
    "Add a step": ["Añadir un paso", "Ajouter une étape", "Schritt hinzufügen", "Adicionar um passo", "Aggiungi un passo", "ステップを追加", "添加步骤", "단계 추가"],
    "Run chain": ["Ejecutar cadena", "Lancer la chaîne", "Kette ausführen", "Executar cadeia", "Esegui catena", "チェーンを実行", "运行链", "체인 실행"],
    "Simple view": ["Vista simple", "Vue simple", "Einfache Ansicht", "Vista simples", "Vista semplice", "シンプル表示", "简洁视图", "간단히 보기"],
    "My looks": ["Mis looks", "Mes looks", "Meine Looks", "Meus looks", "I miei look", "マイルック", "我的风格", "내 룩"],
    "Clear the canvas": ["Vaciar el lienzo", "Vider le canevas", "Arbeitsfläche leeren", "Limpar a tela", "Svuota la tela", "キャンバスをクリア", "清空画布", "캔버스 비우기"],
    "Moodboard": ["Moodboard", "Planche d'ambiance", "Moodboard", "Moodboard", "Moodboard", "ムードボード", "情绪板", "무드보드"],
    // Video
    "Make video": ["Crear vídeo", "Créer la vidéo", "Video erstellen", "Criar vídeo", "Crea video", "動画を作成", "生成视频", "비디오 만들기"],
    "Make a video bigger": ["Agrandar un vídeo", "Agrandir une vidéo", "Video vergrößern", "Aumentar um vídeo", "Ingrandisci un video", "動画を拡大", "放大视频", "비디오 크게 만들기"],
    "Make it bigger": ["Agrandar", "Agrandir", "Vergrößern", "Aumentar", "Ingrandisci", "拡大する", "放大", "크게 만들기"],
    "Choose a video…": ["Elegir un vídeo…", "Choisir une vidéo…", "Video wählen…", "Escolher um vídeo…", "Scegli un video…", "動画を選択…", "选择视频…", "비디오 선택…"],
    "Your clips": ["Tus clips", "Vos clips", "Deine Clips", "Seus clipes", "I tuoi clip", "あなたのクリップ", "你的片段", "내 클립"],
    "Length": ["Duración", "Durée", "Länge", "Duração", "Durata", "長さ", "时长", "길이"],
    // Library
    "Starred only": ["Solo favoritas", "Favoris seulement", "Nur Favoriten", "Só favoritas", "Solo preferite", "お気に入りのみ", "仅星标", "즐겨찾기만"],
    "Hide NSFW": ["Ocultar NSFW", "Masquer NSFW", "NSFW ausblenden", "Ocultar NSFW", "Nascondi NSFW", "NSFWを隠す", "隐藏 NSFW", "NSFW 숨기기"],
    "Hide People": ["Ocultar personas", "Masquer les personnes", "Personen ausblenden", "Ocultar pessoas", "Nascondi persone", "人物を隠す", "隐藏人物", "사람 숨기기"],
    "Compress": ["Comprimir", "Compresser", "Komprimieren", "Comprimir", "Comprimi", "圧縮", "压缩", "압축"],
    "Batch edit & export…": ["Editar y exportar en lote…", "Modifier et exporter par lot…", "Stapel bearbeiten & exportieren…", "Editar e exportar em lote…", "Modifica ed esporta in blocco…", "一括編集と書き出し…", "批量编辑和导出…", "일괄 편집 및 내보내기…"],
    // training & models
    "Start training": ["Empezar el entrenamiento", "Lancer l'entraînement", "Training starten", "Iniciar treinamento", "Avvia l'addestramento", "学習を開始", "开始训练", "학습 시작"],
    "Trigger word": ["Palabra clave", "Mot déclencheur", "Auslösewort", "Palavra-gatilho", "Parola chiave", "トリガーワード", "触发词", "트리거 단어"],
    "Resolution": ["Resolución", "Résolution", "Auflösung", "Resolução", "Risoluzione", "解像度", "分辨率", "해상도"],
    "Convert": ["Convertir", "Convertir", "Umwandeln", "Converter", "Converti", "変換", "转换", "변환"],
    // the Create panel
    "the essentials": ["lo esencial", "l'essentiel", "das Wichtigste", "o essencial", "l'essenziale", "基本", "基本项", "필수 항목"],
    "Tutorial": ["Tutorial", "Tutoriel", "Anleitung", "Tutorial", "Tutorial", "チュートリアル", "教程", "튜토리얼"],
    "collapse all": ["contraer todo", "tout replier", "alle zuklappen", "recolher tudo", "comprimi tutto", "すべて折りたたむ", "全部折叠", "모두 접기"],
    "expand all": ["expandir todo", "tout déplier", "alle aufklappen", "expandir tudo", "espandi tutto", "すべて展開", "全部展开", "모두 펼치기"],
    "Add a model": ["Añadir un modelo", "Ajouter un modèle", "Modell hinzufügen", "Adicionar um modelo", "Aggiungi un modello", "モデルを追加", "添加模型", "모델 추가"],
    "Search models…": ["Buscar modelos…", "Rechercher des modèles…", "Modelle suchen…", "Pesquisar modelos…", "Cerca modelli…", "モデルを検索…", "搜索模型…", "모델 검색…"],
    "— choose a preset —": ["— elige un preajuste —", "— choisir un préréglage —", "— Voreinstellung wählen —", "— escolha uma predefinição —", "— scegli una preimpostazione —", "— プリセットを選択 —", "— 选择预设 —", "— 프리셋 선택 —"],
    "Your images will appear here.": ["Tus imágenes aparecerán aquí.", "Vos images apparaîtront ici.", "Deine Bilder erscheinen hier.", "Suas imagens aparecerão aqui.", "Le tue immagini appariranno qui.", "ここに画像が表示されます。", "你的图片会显示在这里。", "이미지가 여기에 표시됩니다."],
    "Showing the models on this Mac.": ["Se muestran los modelos de este Mac.", "Modèles présents sur ce Mac.", "Die Modelle auf diesem Mac.", "Mostrando os modelos deste Mac.", "Modelli presenti su questo Mac.", "このMacのモデルを表示中。", "显示此 Mac 上的模型。", "이 Mac의 모델을 표시합니다."],
    "All": ["Todo", "Tout", "Alle", "Tudo", "Tutti", "すべて", "全部", "전체"],
    "downloaded": ["descargado", "téléchargé", "heruntergeladen", "baixado", "scaricato", "ダウンロード済み", "已下载", "다운로드됨"],
    "tokens": ["tokens", "jetons", "Tokens", "tokens", "token", "トークン", "词元", "토큰"],
    "Describe the image… or drop a picture here to edit it or turn it into a prompt": ["Describe la imagen… o suelta aquí una imagen para editarla o convertirla en prompt", "Décrivez l'image… ou déposez une image ici pour la modifier ou en faire un prompt", "Beschreibe das Bild… oder lege ein Bild hier ab, um es zu bearbeiten oder in einen Prompt umzuwandeln", "Descreva a imagem… ou solte uma imagem aqui para editá-la ou transformá-la em prompt", "Descrivi l'immagine… o trascina qui un'immagine per modificarla o trasformarla in prompt", "画像を説明…または画像をドロップして編集・プロンプト化", "描述图片…或将图片拖到这里进行编辑或转为提示词", "이미지를 설명하세요… 또는 이미지를 놓아 편집하거나 프롬프트로 바꾸세요"],
    "On": ["Sí", "Oui", "An", "Ligado", "Sì", "オン", "开", "켜짐"],
    "ON": ["SÍ", "OUI", "AN", "LIG", "SÌ", "オン", "开", "켜짐"],
    "Upscale": ["Ampliar", "Agrandir", "Hochskalieren", "Ampliar", "Ingrandisci", "拡大", "放大", "업스케일"],
    "Search prompts or a seed…": ["Buscar prompts o una semilla…", "Chercher un prompt ou une graine…", "Prompts oder Seed suchen…", "Pesquisar prompts ou uma semente…", "Cerca prompt o un seed…", "プロンプトやシードを検索…", "搜索提示词或种子…", "프롬프트나 시드 검색…"],
    "All models": ["Todos los modelos", "Tous les modèles", "Alle Modelle", "Todos os modelos", "Tutti i modelli", "すべてのモデル", "所有模型", "모든 모델"],
    "Image folder": ["Carpeta de imágenes", "Dossier d'images", "Bildordner", "Pasta de imagens", "Cartella immagini", "画像フォルダ", "图片文件夹", "이미지 폴더"],
    "images": ["imágenes", "images", "Bilder", "imagens", "immagini", "枚", "张图片", "장"],
    "selected": ["seleccionadas", "sélectionnées", "ausgewählt", "selecionadas", "selezionate", "選択中", "已选", "선택됨"],
    "Picture": ["Imagen", "Image", "Bild", "Imagem", "Immagine", "画像", "图片", "이미지"],
    "Preview": ["Vista previa", "Aperçu", "Vorschau", "Pré-visualização", "Anteprima", "プレビュー", "预览", "미리 보기"],
    "your picture · the result will appear here": ["tu imagen · el resultado aparecerá aquí", "votre image · le résultat apparaîtra ici", "dein Bild · das Ergebnis erscheint hier", "sua imagem · o resultado aparecerá aqui", "la tua immagine · il risultato apparirà qui", "画像 · 結果はここに表示されます", "你的图片 · 结果会显示在这里", "내 이미지 · 결과가 여기에 표시됩니다"],
  };
  const ORDER = ["es", "fr", "de", "pt", "it", "ja", "zh", "ko"];
  const KEY = "protoart.lang";

  function systemLang() {
    const l = String((navigator.languages && navigator.languages[0]) || navigator.language || "en").toLowerCase();
    const code = l.slice(0, 2);
    return LANGS[code] ? code : "en";
  }
  function stored() { try { return localStorage.getItem(KEY) || "auto"; } catch { return "auto"; } }
  let choice = stored();
  let lang = choice === "auto" ? systemLang() : (LANGS[choice] ? choice : "en");
  let table = null;
  const originals = new WeakMap();  // text node -> its English (so switching back, or to another language, works)

  function build() {
    table = null;
    const i = ORDER.indexOf(lang);
    if (i < 0) return;
    table = new Map();
    const bare = (x) => x.replace(/^[^\p{L}\p{N}]+/u, "").replace(/[^\p{L}\p{N})]+$/u, "");  // ("— choose a preset —" → "choose a preset")
    for (const [en, tr] of Object.entries(T)) {
      if (!tr[i]) continue;
      table.set(en, tr[i]);
      const b0 = bare(en);
      if (b0 && b0 !== en && !table.has(b0)) table.set(b0, bare(tr[i]) || tr[i]);
    }
  }
  // "📚 Templates ▾" -> ["📚 ", "Templates", " ▾"]: the words, and what's around them
  const AROUND = /^([^\p{L}\p{N}]*)(.*?)([^\p{L}]*)$/su;  // (after the words: anything but letters, e.g. " · 0", " ⌘↵", "…")
  function one(text) {
    const m = AROUND.exec(text);
    if (!m) return null;
    const core = m[2];
    if (!core || core.length > 90) return null;
    const hit = table.get(core) || table.get(core + "…") || table.get(core.replace(/…$/, ""));
    return hit ? m[1] + hit + m[3] : null;
  }
  function tr(text) {
    if (!table || !text) return null;
    const whole = one(text);
    if (whole) return whole;
    if (text.includes(" · ")) {  // "Queue · 0", "SDXL · 8-bit download": each part on its own
      const parts = text.split(" · ");
      let any = false;
      const out = parts.map((p) => { const t = one(p); if (t) any = true; return t || p; });
      return any ? out.join(" · ") : null;
    }
    return null;
  }
  function skip(el) {  // (text: never inside what you type, or code)
    return !el || el.closest && el.closest("textarea, input, [contenteditable], .no-translate, code, pre, .prompt-box");
  }
  function noAttrs(el) {  // (attributes: placeholders and tips of boxes you type in are the app's, so they're fine)
    return !el || el.closest && el.closest(".no-translate, code, pre");
  }
  function doText(node) {
    if (skip(node.parentElement)) return;
    const en = originals.has(node) && node.data === originals.get(node).shown ? originals.get(node).en : node.data;
    const t = tr(en);
    if (t && t !== node.data) {
      originals.set(node, { en, shown: t });
      node.data = t;
    } else if (!t && originals.has(node) && node.data === originals.get(node).shown) {
      node.data = originals.get(node).en;  // (back to English)
      originals.delete(node);
    }
  }
  const ATTRS = ["placeholder", "title", "aria-label"];
  function doEl(el) {
    for (const a of ATTRS) {
      if (!el.hasAttribute(a)) continue;
      const cur = el.getAttribute(a), keep = "data-en-" + a;
      const en = el.hasAttribute(keep) && el.getAttribute(keep + "-shown") === cur ? el.getAttribute(keep) : cur;
      const t = tr(en);
      if (t && t !== cur) { el.setAttribute(keep, en); el.setAttribute(keep + "-shown", t); el.setAttribute(a, t); }
      else if (!t && el.hasAttribute(keep) && el.getAttribute(keep + "-shown") === cur) { el.setAttribute(a, en); el.removeAttribute(keep); el.removeAttribute(keep + "-shown"); }
    }
  }
  function walk(root) {
    if (!root) return;
    if (root.nodeType === 3) return doText(root);
    if (root.nodeType !== 1 || noAttrs(root)) return;
    doEl(root);
    const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
    let n;
    while ((n = w.nextNode())) {
      if (n.nodeType === 3) doText(n);
      else if (!noAttrs(n)) doEl(n);
    }
  }
  let obs = null;
  function start() {
    if (obs) obs.disconnect();
    build();
    walk(document.body);
    obs = new MutationObserver((list) => {
      if (!table && lang === "en" && !list.some((m) => m.type === "characterData")) return;
      for (const m of list) {
        if (m.type === "characterData") doText(m.target);
        else if (m.type === "attributes") { if (!noAttrs(m.target)) doEl(m.target); }
        else m.addedNodes.forEach(walk);
      }
    });
    obs.observe(document.body, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRS });
  }
  window.ProtoI18n = {
    LANGS, T,
    get lang() { return lang; },
    get choice() { return choice; },
    systemLang,
    tr: (s) => tr(s) || s,
    set(code) {  // "auto" (the Mac's language) or a language code
      choice = code === "auto" || LANGS[code] ? code : "auto";
      try { localStorage.setItem(KEY, choice); } catch { /* (private mode) */ }
      lang = choice === "auto" ? systemLang() : choice;
      start();
      document.documentElement.lang = lang;
    },
  };
  document.documentElement.lang = lang;
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
