<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE TS>
<TS version="2.1" language="tr_TR">
<context>
    <name>AdvancedPanel</name>
    <message>
        <source>For experienced users. The defaults are what Tunehive does anyway; every change is saved with the run, so it can be repeated exactly.</source>
        <translation>Deneyimli kullanıcılar için. Varsayılanlar Tunehive&apos;ın zaten yaptığı ayarlardır; her değişiklik eğitimle birlikte kaydedilir, böylece birebir tekrarlanabilir.</translation>
    </message>
    <message>
        <source>Linear decay</source>
        <translation>Doğrusal azalma</translation>
    </message>
    <message>
        <source>Cosine</source>
        <translation>Kosinüs</translation>
    </message>
    <message>
        <source>Constant</source>
        <translation>Sabit</translation>
    </message>
    <message>
        <source>Constant after warmup</source>
        <translation>Isınmadan sonra sabit</translation>
    </message>
    <message>
        <source>How the learning rate changes during training.</source>
        <translation>Öğrenme hızının eğitim boyunca nasıl değiştiği.</translation>
    </message>
    <message>
        <source>The learning rate rises from 0 over this share of the steps.</source>
        <translation>Öğrenme hızı adımların bu kadarı boyunca 0&apos;dan yükselir.</translation>
    </message>
    <message>
        <source>Gradients larger than this are scaled down.</source>
        <translation>Bundan büyük gradyanlar küçültülür.</translation>
    </message>
    <message>
        <source>Automatic (AdamW)</source>
        <translation>Otomatik (AdamW)</translation>
    </message>
    <message>
        <source>AdamW</source>
        <translation>AdamW</translation>
    </message>
    <message>
        <source>AdamW 8-bit (less memory, NVIDIA)</source>
        <translation>AdamW 8-bit (daha az bellek, NVIDIA)</translation>
    </message>
    <message>
        <source>Paged AdamW 8-bit (least memory, NVIDIA)</source>
        <translation>Paged AdamW 8-bit (en az bellek, NVIDIA)</translation>
    </message>
    <message>
        <source>Adafactor (less memory)</source>
        <translation>Adafactor (daha az bellek)</translation>
    </message>
    <message>
        <source>Learn from the answers only</source>
        <translation>Sadece cevaplardan öğren</translation>
    </message>
    <message>
        <source>The model learns to write the answers, not to repeat the questions. Usually better; turn off only for plain text.</source>
        <translation>Model soruları tekrarlamayı değil cevapları yazmayı öğrenir. Genelde daha iyidir; sadece düz metin için kapatın.</translation>
    </message>
    <message>
        <source>Pack short examples together (faster)</source>
        <translation>Kısa örnekleri birleştir (daha hızlı)</translation>
    </message>
    <message>
        <source>Off</source>
        <translation>Kapalı</translation>
    </message>
    <message>
        <source>Noise on the embeddings while training (NEFTune); 5 is a common value.</source>
        <translation>Eğitim sırasında gömmelere gürültü ekler (NEFTune); 5 yaygın bir değerdir.</translation>
    </message>
    <message>
        <source>Automatic</source>
        <translation>Otomatik</translation>
    </message>
    <message>
        <source>PyTorch SDPA</source>
        <translation>PyTorch SDPA</translation>
    </message>
    <message>
        <source>Eager (slowest, most compatible)</source>
        <translation>Eager (en yavaş, en uyumlu)</translation>
    </message>
    <message>
        <source>FlashAttention 2 (needs flash-attn)</source>
        <translation>FlashAttention 2 (flash-attn gerekir)</translation>
    </message>
    <message>
        <source>Rank-stabilized LoRA (rsLoRA)</source>
        <translation>Rank-stabilized LoRA (rsLoRA)</translation>
    </message>
    <message>
        <source>Steadier training at high LoRA ranks.</source>
        <translation>Yüksek LoRA rank değerlerinde daha dengeli eğitim.</translation>
    </message>
    <message>
        <source>DoRA (often a little better, slower)</source>
        <translation>DoRA (çoğu zaman biraz daha iyi, daha yavaş)</translation>
    </message>
    <message>
        <source>Stop when the validation loss has not improved for this many validation passes. Needs a validation split.</source>
        <translation>Doğrulama loss&apos;u bu kadar doğrulama turu boyunca iyileşmezse durdurur. Doğrulama bölümü gerekir.</translation>
    </message>
    <message>
        <source>Learning rate schedule</source>
        <translation>Öğrenme hızı planı</translation>
    </message>
    <message>
        <source>Warmup</source>
        <translation>Isınma</translation>
    </message>
    <message>
        <source>Weight decay</source>
        <translation>Ağırlık azaltma (weight decay)</translation>
    </message>
    <message>
        <source>Gradient clipping</source>
        <translation>Gradyan kırpma</translation>
    </message>
    <message>
        <source>Optimizer</source>
        <translation>Optimizer</translation>
    </message>
    <message>
        <source>Loss</source>
        <translation>Loss</translation>
    </message>
    <message>
        <source>Packing</source>
        <translation>Birleştirme (packing)</translation>
    </message>
    <message>
        <source>NEFTune noise</source>
        <translation>NEFTune gürültüsü</translation>
    </message>
    <message>
        <source>Attention</source>
        <translation>Attention</translation>
    </message>
    <message>
        <source>LoRA variant</source>
        <translation>LoRA türü</translation>
    </message>
    <message>
        <source>Early stopping</source>
        <translation>Erken durdurma</translation>
    </message>
    <message>
        <source>Back to defaults</source>
        <translation>Varsayılanlara dön</translation>
    </message>
</context>
<context>
    <name>AdviceList</name>
    <message>
        <source>Run again with %1 epochs</source>
        <translation>%1 epoch ile yeniden eğit</translation>
    </message>
    <message>
        <source>Use QLoRA</source>
        <translation>QLoRA kullan</translation>
    </message>
    <message>
        <source>Use %1 epochs</source>
        <translation>%1 epoch kullan</translation>
    </message>
    <message>
        <source>Use learning rate %1</source>
        <translation>Öğrenme oranını %1 yap</translation>
    </message>
    <message>
        <source>Use LoRA rank %1</source>
        <translation>LoRA rank&apos;ı %1 yap</translation>
    </message>
    <message>
        <source>Use batch size %1</source>
        <translation>Batch boyutunu %1 yap</translation>
    </message>
    <message>
        <source>Use max length %1</source>
        <translation>Maks. uzunluğu %1 yap</translation>
    </message>
    <message>
        <source>Turn on gradient checkpointing</source>
        <translation>Gradient checkpointing&apos;i aç</translation>
    </message>
</context>
<context>
    <name>AnalysisDialog</name>
    <message>
        <source>Analysis of %1</source>
        <translation>%1 analizi</translation>
    </message>
    <message>
        <source>Rows</source>
        <translation>Satır</translation>
    </message>
    <message>
        <source>Kind</source>
        <translation>Tür</translation>
    </message>
    <message>
        <source>Repeated</source>
        <translation>Tekrar eden</translation>
    </message>
    <message>
        <source>Empty</source>
        <translation>Boş</translation>
    </message>
    <message>
        <source>Labels</source>
        <translation>Etiketler</translation>
    </message>
    <message>
        <source>Label</source>
        <translation>Etiket</translation>
    </message>
    <message>
        <source>Share</source>
        <translation>Pay</translation>
    </message>
    <message>
        <source>Columns</source>
        <translation>Sütunlar</translation>
    </message>
    <message>
        <source>Column</source>
        <translation>Sütun</translation>
    </message>
    <message>
        <source>Filled</source>
        <translation>Dolu</translation>
    </message>
    <message>
        <source>Type</source>
        <translation>Tip</translation>
    </message>
    <message>
        <source>Different values</source>
        <translation>Farklı değer</translation>
    </message>
    <message>
        <source>Topics</source>
        <translation>Konular</translation>
    </message>
    <message>
        <source>Group by topic</source>
        <translation>Konuya göre grupla</translation>
    </message>
    <message>
        <source>Groups similar texts with the local embedding model (downloaded once, about 470 MB). Useful for unlabeled data: each group may need a label.</source>
        <translation>Benzer metinleri yerel embedding modeliyle gruplar (bir kez indirilir, yaklaşık 470 MB). Etiketsiz veride işe yarar: her grup bir etiket gerektirebilir.</translation>
    </message>
    <message>
        <source>Texts</source>
        <translation>Metinler</translation>
    </message>
    <message>
        <source>Telling words</source>
        <translation>Ayırt edici kelimeler</translation>
    </message>
    <message>
        <source>Example</source>
        <translation>Örnek</translation>
    </message>
    <message>
        <source>Close</source>
        <translation>Kapat</translation>
    </message>
    <message>
        <source>Instruction</source>
        <translation>Talimat</translation>
    </message>
    <message>
        <source>Chat</source>
        <translation>Sohbet</translation>
    </message>
    <message>
        <source>Texts with labels</source>
        <translation>Etiketli metinler</translation>
    </message>
    <message>
        <source>Text column: %1</source>
        <translation>Metin sütunu: %1</translation>
    </message>
    <message>
        <source>Text length: %1 to %2 characters, half are under %3.</source>
        <translation>Metin uzunluğu: %1 ile %2 karakter arası, yarısı %3 karakterin altında.</translation>
    </message>
    <message>
        <source>%1 rows are longer than %2 characters and may be cut in training.</source>
        <translation>%1 satır %2 karakterden uzun; eğitimde kesilebilir.</translation>
    </message>
    <message>
        <source>Turkish</source>
        <translation>Türkçe</translation>
    </message>
    <message>
        <source>English</source>
        <translation>İngilizce</translation>
    </message>
    <message>
        <source>other</source>
        <translation>diğer</translation>
    </message>
    <message>
        <source>Languages (a rough guess): %1</source>
        <translation>Diller (kaba bir tahmin): %1</translation>
    </message>
    <message>
        <source>%1 rows repeat an earlier row; training uses each text once.</source>
        <translation>%1 satır önceki bir satırı tekrar ediyor; eğitim her metni bir kez kullanır.</translation>
    </message>
    <message>
        <source>Column %1: %2 labeled, %3 without a label, %4 different labels.</source>
        <translation>%1 sütunu: %2 etiketli, %3 etiketsiz, %4 farklı etiket.</translation>
    </message>
    <message>
        <source>The labels are uneven: the most common has %1 times the rows of the rarest.</source>
        <translation>Etiketler dengesiz: en yaygın etiket, en nadir olanın %1 katı satıra sahip.</translation>
    </message>
    <message>
        <source>Text</source>
        <translation>Metin</translation>
    </message>
    <message>
        <source>Number</source>
        <translation>Sayı</translation>
    </message>
    <message>
        <source>Yes/no</source>
        <translation>Evet/hayır</translation>
    </message>
    <message>
        <source>List</source>
        <translation>Liste</translation>
    </message>
    <message>
        <source>Object</source>
        <translation>Nesne</translation>
    </message>
    <message>
        <source>Mixed</source>
        <translation>Karışık</translation>
    </message>
    <message>
        <source>Grouping the texts by topic…</source>
        <translation>Metinler konuya göre gruplanıyor…</translation>
    </message>
    <message>
        <source>%1 groups. The words are the ones that set each group apart.</source>
        <translation>%1 grup. Kelimeler, her grubu diğerlerinden ayıranlar.</translation>
    </message>
</context>
<context>
    <name>ApproachCard</name>
    <message>
        <source>Recommended approach</source>
        <translation>Önerilen yol</translation>
    </message>
    <message>
        <source>The answers need:</source>
        <translation>Cevaplarda önemli olan:</translation>
    </message>
    <message>
        <source>Not sure yet</source>
        <translation>Henüz emin değilim</translation>
    </message>
    <message>
        <source>Exact facts from the documents</source>
        <translation>Belgelerdeki kesin bilgiler</translation>
    </message>
    <message>
        <source>A style, format or behavior</source>
        <translation>Bir üslup, biçim ya da davranış</translation>
    </message>
    <message>
        <source>Tunehive weighs the approaches by what matters to you</source>
        <translation>Tunehive yolları sizin için önemli olana göre tartar</translation>
    </message>
    <message>
        <source>Add documents or training data first</source>
        <translation>Önce belge ya da eğitim verisi ekleyin</translation>
    </message>
    <message>
        <source>Documents only: the base model answers from the documents</source>
        <translation>Yalnızca belgeler: temel model belgelerden cevap verir</translation>
    </message>
    <message>
        <source>Fine-tune the model</source>
        <translation>Modeli ince ayarlayın</translation>
    </message>
    <message>
        <source>Both: fine-tune and answer from the documents</source>
        <translation>İkisi birden: ince ayar yapın ve belgelerden cevap verin</translation>
    </message>
    <message>
        <source>Next: %1</source>
        <translation>Sıradaki adım: %1</translation>
    </message>
    <message>
        <source>Open Documents</source>
        <translation>Belgeleri aç</translation>
    </message>
    <message>
        <source>Open Questions</source>
        <translation>Soruları aç</translation>
    </message>
    <message>
        <source>Open Dataset</source>
        <translation>Veri setini aç</translation>
    </message>
    <message>
        <source>Choose a base model</source>
        <translation>Temel model seçin</translation>
    </message>
    <message>
        <source>Open Evaluation</source>
        <translation>Değerlendirmeyi aç</translation>
    </message>
    <message>
        <source>Open Publish</source>
        <translation>Yayınla&apos;yı aç</translation>
    </message>
</context>
<context>
    <name>ColumnsDialog</name>
    <message>
        <source>Label %1</source>
        <translation>%1 dosyasını etiketle</translation>
    </message>
    <message>
        <source>None: nothing is labeled yet</source>
        <translation>Yok: henüz hiçbir şey etiketli değil</translation>
    </message>
    <message>
        <source>Texts</source>
        <translation>Metinler</translation>
    </message>
    <message>
        <source>Existing labels</source>
        <translation>Mevcut etiketler</translation>
    </message>
</context>
<context>
    <name>CommandPalette</name>
    <message>
        <source>Commands</source>
        <translation>Komutlar</translation>
    </message>
    <message>
        <source>Type a command, e.g. new run, try, compare…</source>
        <translation>Bir komut yazın: yeni eğitim, dene, karşılaştır…</translation>
    </message>
    <message>
        <source>Enter runs the command · Esc closes · Ctrl+K opens this</source>
        <translation>Enter komutu çalıştırır · Esc kapatır · Ctrl+K bunu açar</translation>
    </message>
</context>
<context>
    <name>CompareDialog</name>
    <message>
        <source>Compare runs</source>
        <translation>Eğitimleri karşılaştır</translation>
    </message>
    <message>
        <source>Step</source>
        <translation>Adım</translation>
    </message>
    <message>
        <source>Only the settings that differ</source>
        <translation>Sadece farklı olan ayarlar</translation>
    </message>
    <message>
        <source>Close</source>
        <translation>Kapat</translation>
    </message>
    <message>
        <source>No finished runs to compare yet.</source>
        <translation>Henüz karşılaştırılacak bitmiş eğitim yok.</translation>
    </message>
    <message>
        <source>Results</source>
        <translation>Sonuçlar</translation>
    </message>
    <message>
        <source>Settings</source>
        <translation>Ayarlar</translation>
    </message>
    <message>
        <source>These runs used different dataset versions: compare their validation losses with care, or evaluate them on the same eval set.</source>
        <translation>Bu eğitimler farklı veri seti versiyonları kullandı: doğrulama loss&apos;larını dikkatle karşılaştırın ya da aynı değerlendirme setiyle değerlendirin.</translation>
    </message>
</context>
<context>
    <name>DataEditorPage</name>
    <message>
        <source>Review and fix the dataset</source>
        <translation>Veri setini gözden geçir ve düzelt</translation>
    </message>
    <message>
        <source>Back</source>
        <translation>Geri</translation>
    </message>
    <message>
        <source>Save as a new file…</source>
        <translation>Yeni dosya olarak kaydet…</translation>
    </message>
    <message>
        <source>Rows</source>
        <translation>Satırlar</translation>
    </message>
    <message>
        <source>Possible problems</source>
        <translation>Olası sorunlar</translation>
    </message>
    <message>
        <source>Your changes</source>
        <translation>Değişiklikleriniz</translation>
    </message>
    <message>
        <source>All rows</source>
        <translation>Tüm satırlar</translation>
    </message>
    <message>
        <source>Marked to fix</source>
        <translation>Düzeltilecekler</translation>
    </message>
    <message>
        <source>Reviewed</source>
        <translation>Gözden geçirildi</translation>
    </message>
    <message>
        <source>Changed</source>
        <translation>Değiştirilenler</translation>
    </message>
    <message>
        <source>Added</source>
        <translation>Eklenenler</translation>
    </message>
    <message>
        <source>Deleted</source>
        <translation>Silinenler</translation>
    </message>
    <message>
        <source>Search the questions and answers</source>
        <translation>Sorularda ve cevaplarda ara</translation>
    </message>
    <message>
        <source>Remove repeated questions</source>
        <translation>Tekrarlanan soruları kaldır</translation>
    </message>
    <message>
        <source>Remove empty rows</source>
        <translation>Boş satırları kaldır</translation>
    </message>
    <message>
        <source>Add a row</source>
        <translation>Satır ekle</translation>
    </message>
    <message>
        <source>Add answers rated 👎 in Chat</source>
        <translation>Chat&apos;te 👎 alan cevapları ekle</translation>
    </message>
    <message>
        <source>#</source>
        <translation>#</translation>
    </message>
    <message>
        <source>Question</source>
        <translation>Soru</translation>
    </message>
    <message>
        <source>Answer</source>
        <translation>Cevap</translation>
    </message>
    <message>
        <source>Notes</source>
        <translation>Notlar</translation>
    </message>
    <message>
        <source>Needs a fix</source>
        <translation>Düzeltilmeli</translation>
    </message>
    <message>
        <source>Delete row</source>
        <translation>Satırı sil</translation>
    </message>
    <message>
        <source>Restore row</source>
        <translation>Satırı geri al</translation>
    </message>
    <message>
        <source>Apply</source>
        <translation>Uygula</translation>
    </message>
    <message>
        <source>%1 · Fix answers, remove rows that would teach the wrong thing, and save the result as a new file. The original file is never changed.</source>
        <translation>%1 · Cevapları düzeltin, yanlış şey öğretecek satırları kaldırın ve sonucu yeni bir dosya olarak kaydedin. Orijinal dosya hiçbir zaman değişmez.</translation>
    </message>
    <message>
        <source>%1 changed, %2 added, %3 removed</source>
        <translation>%1 değiştirildi, %2 eklendi, %3 kaldırıldı</translation>
    </message>
    <message>
        <source>No row selected</source>
        <translation>Satır seçilmedi</translation>
    </message>
    <message>
        <source>Row %1</source>
        <translation>Satır %1</translation>
    </message>
    <message>
        <source>New row</source>
        <translation>Yeni satır</translation>
    </message>
    <message>
        <source>Question or instruction</source>
        <translation>Soru ya da talimat</translation>
    </message>
    <message>
        <source>Context (optional)</source>
        <translation>Bağlam (isteğe bağlı)</translation>
    </message>
    <message>
        <source>Answer the assistant should give</source>
        <translation>Asistanın vermesi gereken cevap</translation>
    </message>
    <message>
        <source>Instructions for the assistant</source>
        <translation>Asistana talimatlar</translation>
    </message>
    <message>
        <source>User</source>
        <translation>Kullanıcı</translation>
    </message>
    <message>
        <source>Assistant</source>
        <translation>Asistan</translation>
    </message>
    <message>
        <source>Row updated.</source>
        <translation>Satır güncellendi.</translation>
    </message>
    <message>
        <source>%1 repeated questions removed; the first of each was kept.</source>
        <translation>%1 tekrarlanan soru kaldırıldı; her birinin ilki tutuldu.</translation>
    </message>
    <message>
        <source>%1 rows with an empty question or answer removed.</source>
        <translation>Sorusu ya da cevabı boş %1 satır kaldırıldı.</translation>
    </message>
    <message>
        <source>Save the fixed dataset</source>
        <translation>Düzeltilmiş veri setini kaydet</translation>
    </message>
    <message>
        <source>JSON Lines (*.jsonl)</source>
        <translation>JSON Lines (*.jsonl)</translation>
    </message>
    <message>
        <source>to fix</source>
        <translation>düzeltilecek</translation>
    </message>
    <message>
        <source>reviewed</source>
        <translation>gözden geçirildi</translation>
    </message>
    <message>
        <source>from Chat</source>
        <translation>Chat&apos;ten</translation>
    </message>
    <message>
        <source>changed</source>
        <translation>değişti</translation>
    </message>
    <message>
        <source>deleted</source>
        <translation>silindi</translation>
    </message>
    <message>
        <source>empty</source>
        <translation>boş</translation>
    </message>
    <message>
        <source>repeated question</source>
        <translation>tekrarlanan soru</translation>
    </message>
    <message>
        <source>very long</source>
        <translation>çok uzun</translation>
    </message>
    <message>
        <source>very short answer</source>
        <translation>çok kısa cevap</translation>
    </message>
    <message>
        <source>answer repeats the question</source>
        <translation>cevap soruyu tekrarlıyor</translation>
    </message>
    <message>
        <source>The question or the answer is empty: the model learns nothing from it.</source>
        <translation>Soru ya da cevap boş: model bundan hiçbir şey öğrenmez.</translation>
    </message>
    <message>
        <source>The same question appears more than once. If the answers differ, the model learns both; keep the right one.</source>
        <translation>Aynı soru birden fazla kez geçiyor. Cevaplar farklıysa model ikisini de öğrenir; doğru olanı tutun.</translation>
    </message>
    <message>
        <source>This example is very long; training may cut off the end of its answer.</source>
        <translation>Bu örnek çok uzun; eğitim cevabının sonunu kesebilir.</translation>
    </message>
    <message>
        <source>The answer is only a few characters. Is that really the whole answer?</source>
        <translation>Cevap yalnızca birkaç karakter. Gerçekten cevabın tamamı bu mu?</translation>
    </message>
    <message>
        <source>The answer only repeats the question: the model would learn to echo.</source>
        <translation>Cevap yalnızca soruyu tekrarlıyor: model soruyu tekrar etmeyi öğrenir.</translation>
    </message>
</context>
<context>
    <name>DatasetStep</name>
    <message>
        <source>Dataset</source>
        <translation>Veri seti</translation>
    </message>
    <message>
        <source>A JSONL, CSV or Parquet file in instruction format or chat (messages) format, or a dataset from Hugging Face.</source>
        <translation>Instruction ya da chat (messages) formatında bir JSONL, CSV veya Parquet dosyası, ya da Hugging Face&apos;ten bir veri seti.</translation>
    </message>
    <message>
        <source>No file chosen</source>
        <translation>Dosya seçilmedi</translation>
    </message>
    <message>
        <source>Choose file…</source>
        <translation>Dosya seç…</translation>
    </message>
    <message>
        <source>From Hugging Face…</source>
        <translation>Hugging Face&apos;ten…</translation>
    </message>
    <message>
        <source>Rows</source>
        <translation>Satır</translation>
    </message>
    <message>
        <source>Format</source>
        <translation>Format</translation>
    </message>
    <message>
        <source>Training / validation</source>
        <translation>Eğitim / doğrulama</translation>
    </message>
    <message>
        <source>First rows</source>
        <translation>İlk satırlar</translation>
    </message>
    <message>
        <source>Review and fix…</source>
        <translation>Gözden geçir ve düzelt…</translation>
    </message>
    <message>
        <source>See every row, find likely problems, fix them and save a new file.</source>
        <translation>Her satırı görün, olası sorunları bulun, düzeltin ve yeni bir dosya olarak kaydedin.</translation>
    </message>
    <message>
        <source>Analyze…</source>
        <translation>Analiz et…</translation>
    </message>
    <message>
        <source>Columns, repeated and empty rows, lengths, languages, labels and topics.</source>
        <translation>Sütunlar, tekrar eden ve boş satırlar, uzunluklar, diller, etiketler ve konular.</translation>
    </message>
    <message>
        <source>Personal data…</source>
        <translation>Kişisel veri…</translation>
    </message>
    <message>
        <source>Find e-mail addresses, phone numbers, ID numbers and more, and mask them.</source>
        <translation>E-posta adreslerini, telefon numaralarını, kimlik numaralarını ve daha fazlasını bulun ve maskeleyin.</translation>
    </message>
    <message>
        <source>Continue to model</source>
        <translation>Modele geç</translation>
    </message>
    <message>
        <source>Choose a dataset</source>
        <translation>Bir veri seti seçin</translation>
    </message>
    <message>
        <source>Datasets (*.jsonl *.csv *.parquet);;All files (*)</source>
        <translation>Veri setleri (*.jsonl *.csv *.parquet);;Tüm dosyalar (*)</translation>
    </message>
    <message>
        <source>Downloading %1 from Hugging Face…</source>
        <translation>%1, Hugging Face&apos;ten indiriliyor…</translation>
    </message>
    <message>
        <source>Checking the dataset…</source>
        <translation>Veri seti kontrol ediliyor…</translation>
    </message>
    <message>
        <source>Use Review and fix to correct these rows.</source>
        <translation>Bu satırları düzeltmek için Gözden geçir ve düzelt&apos;i kullanın.</translation>
    </message>
    <message>
        <source>Instruction</source>
        <translation>Talimat</translation>
    </message>
    <message>
        <source>Chat</source>
        <translation>Sohbet</translation>
    </message>
    <message>
        <source>From Hugging Face: %1 (%2), license %3</source>
        <translation>Hugging Face&apos;ten: %1 (%2), lisans %3</translation>
    </message>
    <message>
        <source>unknown</source>
        <translation>bilinmiyor</translation>
    </message>
    <message>
        <source>%1 duplicate rows will be skipped.</source>
        <translation>%1 tekrar eden satır atlanacak.</translation>
    </message>
    <message>
        <source>Conversation</source>
        <translation>Konuşma</translation>
    </message>
    <message>
        <source>Input</source>
        <translation>Girdi</translation>
    </message>
    <message>
        <source>Output</source>
        <translation>Çıktı</translation>
    </message>
</context>
<context>
    <name>EnvironmentPanel</name>
    <message>
        <source>The libraries Tunehive trains with on this computer. Every run records these versions, so a version can be rebuilt with the same software.</source>
        <translation>Tunehive&apos;ın bu bilgisayarda eğitim yaptığı kütüphaneler. Her eğitim bu sürümleri kaydeder; böylece bir sürüm aynı yazılımla yeniden oluşturulabilir.</translation>
    </message>
    <message>
        <source>Reading the environment…</source>
        <translation>Ortam okunuyor…</translation>
    </message>
    <message>
        <source>Copy for a bug report</source>
        <translation>Hata bildirimi için kopyala</translation>
    </message>
    <message>
        <source>Apple GPU (MPS)</source>
        <translation>Apple GPU (MPS)</translation>
    </message>
    <message>
        <source>CPU only</source>
        <translation>Yalnızca CPU</translation>
    </message>
    <message>
        <source>Yes</source>
        <translation>Evet</translation>
    </message>
    <message>
        <source>No</source>
        <translation>Hayır</translation>
    </message>
    <message>
        <source>System</source>
        <translation>Sistem</translation>
    </message>
    <message>
        <source>Device</source>
        <translation>Cihaz</translation>
    </message>
    <message>
        <source>PyTorch CUDA build</source>
        <translation>PyTorch CUDA derlemesi</translation>
    </message>
    <message>
        <source>none (CPU build)</source>
        <translation>yok (CPU derlemesi)</translation>
    </message>
    <message>
        <source>QLoRA (4-bit) possible</source>
        <translation>QLoRA (4-bit) mümkün</translation>
    </message>
    <message>
        <source>FlashAttention 2 possible</source>
        <translation>FlashAttention 2 mümkün</translation>
    </message>
    <message>
        <source>not installed</source>
        <translation>kurulu değil</translation>
    </message>
</context>
<context>
    <name>EvaluationPage</name>
    <message>
        <source>Evaluation</source>
        <translation>Değerlendirme</translation>
    </message>
    <message>
        <source>Score a finished run on your own test questions and see what regressed.</source>
        <translation>Biten bir run&apos;ı kendi test sorularınızla puanlayın ve neyin gerilediğini görün.</translation>
    </message>
    <message>
        <source>No finished runs yet</source>
        <translation>Henüz biten run yok</translation>
    </message>
    <message>
        <source>No file chosen</source>
        <translation>Dosya seçilmedi</translation>
    </message>
    <message>
        <source>Choose file…</source>
        <translation>Dosya seç…</translation>
    </message>
    <message>
        <source>A chat model: Hugging Face ID, for example Qwen/Qwen2.5-1.5B-Instruct</source>
        <translation>Bir sohbet modeli: Hugging Face kimliği, örneğin Qwen/Qwen2.5-1.5B-Instruct</translation>
    </message>
    <message>
        <source>A Hugging Face model ID or a model folder on this computer</source>
        <translation>Bir Hugging Face model kimliği ya da bu bilgisayardaki bir model klasörü</translation>
    </message>
    <message>
        <source>Run</source>
        <translation>Run</translation>
    </message>
    <message>
        <source>Eval set</source>
        <translation>Eval seti</translation>
    </message>
    <message>
        <source>Evaluate</source>
        <translation>Değerlendir</translation>
    </message>
    <message>
        <source>Cancel</source>
        <translation>İptal</translation>
    </message>
    <message>
        <source>Improved</source>
        <translation>İyileşen</translation>
    </message>
    <message>
        <source>Regressed</source>
        <translation>Gerileyen</translation>
    </message>
    <message>
        <source>Unchanged</source>
        <translation>Değişmeyen</translation>
    </message>
    <message>
        <source>Pass rate</source>
        <translation>Geçme oranı</translation>
    </message>
    <message>
        <source>Mean score</source>
        <translation>Ortalama puan</translation>
    </message>
    <message>
        <source>Questions</source>
        <translation>Sorular</translation>
    </message>
    <message>
        <source>ID</source>
        <translation>ID</translation>
    </message>
    <message>
        <source>Check</source>
        <translation>Kontrol</translation>
    </message>
    <message>
        <source>Question</source>
        <translation>Soru</translation>
    </message>
    <message>
        <source>Change</source>
        <translation>Değişim</translation>
    </message>
    <message>
        <source>Before</source>
        <translation>Önce</translation>
    </message>
    <message>
        <source>After</source>
        <translation>Sonra</translation>
    </message>
    <message>
        <source>Select a question to compare the answers</source>
        <translation>Cevapları karşılaştırmak için bir soru seçin</translation>
    </message>
    <message>
        <source>Expected answer</source>
        <translation>Beklenen cevap</translation>
    </message>
    <message>
        <source>loss %1</source>
        <translation>kayıp %1</translation>
    </message>
    <message>
        <source>No training: a base model with the documents</source>
        <translation>Eğitimsiz: belgelerle bir temel model</translation>
    </message>
    <message>
        <source>Choose an eval set</source>
        <translation>Bir eval seti seçin</translation>
    </message>
    <message>
        <source>JSON Lines (*.jsonl);;All files (*)</source>
        <translation>JSON Lines (*.jsonl);;Tüm dosyalar (*)</translation>
    </message>
    <message>
        <source>Checking the eval set…</source>
        <translation>Eval seti kontrol ediliyor…</translation>
    </message>
    <message>
        <source>%1 questions · %2</source>
        <translation>%1 soru · %2</translation>
    </message>
    <message>
        <source>No training needed: the base model answers only from the assistant&apos;s documents. Its answers with and without the documents are compared question by question.</source>
        <translation>Eğitim gerekmez: temel model yalnızca asistanın belgelerinden cevap verir. Belgelerle ve belgeler olmadan verdiği cevaplar soru soru karşılaştırılır.</translation>
    </message>
    <message>
        <source>Answers from the base model, %1 and the selected run are generated and compared question by question.</source>
        <translation>Temel model, %1 ve seçili run&apos;ın cevapları üretilip soru soru karşılaştırılır.</translation>
    </message>
    <message>
        <source>There is no version yet, so the selected run is compared with the base model.</source>
        <translation>Henüz versiyon yok, bu yüzden seçili run temel modelle karşılaştırılır.</translation>
    </message>
    <message>
        <source>Evaluate again</source>
        <translation>Yeniden değerlendir</translation>
    </message>
    <message>
        <source>Cancelling…</source>
        <translation>İptal ediliyor…</translation>
    </message>
    <message>
        <source>Generating and scoring answers… %1</source>
        <translation>Cevaplar üretiliyor ve puanlanıyor… %1</translation>
    </message>
    <message>
        <source>All (%1)</source>
        <translation>Tümü (%1)</translation>
    </message>
    <message>
        <source>This evaluation is version %1.</source>
        <translation>Bu değerlendirme, %1 versiyonu.</translation>
    </message>
    <message>
        <source>This run is version %1.</source>
        <translation>Bu run, %1 versiyonu.</translation>
    </message>
    <message>
        <source>The documents changed after this evaluation. Evaluate again before creating a version.</source>
        <translation>Bu değerlendirmeden sonra belgeler değişti. Versiyon oluşturmadan önce yeniden değerlendirin.</translation>
    </message>
    <message>
        <source>This evaluation was compared with %1, but the latest version is now %2. Evaluate again before creating a version.</source>
        <translation>Bu değerlendirme %1 ile karşılaştırıldı, ama en son versiyon artık %2. Versiyon oluşturmadan önce yeniden değerlendirin.</translation>
    </message>
    <message>
        <source>the base model</source>
        <translation>temel model</translation>
    </message>
    <message>
        <source>Base model %1, no training · answers only from the documents</source>
        <translation>Temel model %1, eğitimsiz · yalnızca belgelerden cevap verir</translation>
    </message>
    <message>
        <source>%1 eval questions also appear in the training data, so their scores are too optimistic.</source>
        <translation>%1 eval sorusu eğitim verisinde de geçiyor, bu yüzden puanları fazla iyimser.</translation>
    </message>
    <message>
        <source>%1 questions from %2, compared with %3 · evaluated %4 · up to %5 new tokens per answer</source>
        <translation>%2 setinden %1 soru, %3 ile karşılaştırıldı · %4 değerlendirildi · cevap başına en fazla %5 yeni token</translation>
    </message>
    <message>
        <source>of pass/fail checks</source>
        <translation>geçti/kaldı kontrollerinde</translation>
    </message>
    <message>
        <source>pass</source>
        <translation>geçti</translation>
    </message>
    <message>
        <source>fail</source>
        <translation>kaldı</translation>
    </message>
    <message>
        <source>Question %1 · %2</source>
        <translation>Soru %1 · %2</translation>
    </message>
    <message>
        <source>the base model without the documents</source>
        <translation>belgeler olmadan temel model</translation>
    </message>
    <message>
        <source>Base model</source>
        <translation>Temel model</translation>
    </message>
    <message>
        <source>Train a run first; it can be evaluated once it has finished. Or add documents to the assistant to answer from them without training.</source>
        <translation>Önce bir run eğitin; bittiğinde değerlendirilebilir. Ya da eğitim olmadan belgelerden cevap vermesi için asistana belge ekleyin.</translation>
    </message>
    <message>
        <source>Without the documents</source>
        <translation>Belgeler olmadan</translation>
    </message>
    <message>
        <source>Previous version</source>
        <translation>Önceki versiyon</translation>
    </message>
    <message>
        <source>This run</source>
        <translation>Bu run</translation>
    </message>
    <message>
        <source>With the documents</source>
        <translation>Belgelerle</translation>
    </message>
    <message>
        <source>Score %1</source>
        <translation>Puan %1</translation>
    </message>
    <message>
        <source>Passed</source>
        <translation>Geçti</translation>
    </message>
    <message>
        <source>Failed</source>
        <translation>Kaldı</translation>
    </message>
    <message>
        <source>(empty answer)</source>
        <translation>(boş cevap)</translation>
    </message>
    <message>
        <source>Create version %1</source>
        <translation>%1 versiyonunu oluştur</translation>
    </message>
    <message>
        <source>Evaluate again with the current documents.</source>
        <translation>Güncel belgelerle yeniden değerlendirin.</translation>
    </message>
    <message>
        <source>Evaluate again to compare with the latest version.</source>
        <translation>En son versiyonla karşılaştırmak için yeniden değerlendirin.</translation>
    </message>
    <message>
        <source>%1 questions regressed. Check their answers before creating the version.</source>
        <translation>%1 soruda gerileme var. Versiyonu oluşturmadan önce cevaplarına bakın.</translation>
    </message>
    <message>
        <source>No regressions compared with %1.</source>
        <translation>%1 ile karşılaştırıldığında gerileme yok.</translation>
    </message>
</context>
<context>
    <name>ExportPage</name>
    <message>
        <source>Export</source>
        <translation>Dışa aktar</translation>
    </message>
    <message>
        <source>Export a version to use it outside Tunehive. Every export includes a model card and SHA-256 hashes of its files.</source>
        <translation>Bir versiyonu Tunehive dışında kullanmak için dışa aktarın. Her dışa aktarımda bir model kartı ve dosyaların SHA-256 özetleri bulunur.</translation>
    </message>
    <message>
        <source>No versions yet</source>
        <translation>Henüz versiyon yok</translation>
    </message>
    <message>
        <source>Evaluate a run and turn it into a version; versions can be exported.</source>
        <translation>Bir run&apos;ı değerlendirip versiyona dönüştürün; versiyonlar dışa aktarılabilir.</translation>
    </message>
    <message>
        <source>Version</source>
        <translation>Versiyon</translation>
    </message>
    <message>
        <source>Base model</source>
        <translation>Temel model</translation>
    </message>
    <message>
        <source>Dataset</source>
        <translation>Veri seti</translation>
    </message>
    <message>
        <source>Evaluation</source>
        <translation>Değerlendirme</translation>
    </message>
    <message>
        <source>Format</source>
        <translation>Biçim</translation>
    </message>
    <message>
        <source>Merged model</source>
        <translation>Birleştirilmiş model</translation>
    </message>
    <message>
        <source>LoRA adapter</source>
        <translation>LoRA adaptörü</translation>
    </message>
    <message>
        <source>One standalone model: the adapter merged into a 16-bit copy of the base model. Loads with plain transformers. Merging runs on the CPU and needs memory for the whole model.</source>
        <translation>Tek başına çalışan bir model: adaptör, temel modelin 16-bit kopyasına birleştirilir. Düz transformers ile yüklenir. Birleştirme CPU&apos;da çalışır ve modelin tamamı kadar bellek ister.</translation>
    </message>
    <message>
        <source>Weights</source>
        <translation>Ağırlıklar</translation>
    </message>
    <message>
        <source>Only the trained LoRA weights, usually a few megabytes. Load them on top of the same base model.</source>
        <translation>Yalnızca eğitilen LoRA ağırlıkları, genellikle birkaç megabayt. Aynı temel modelin üzerine yüklenir.</translation>
    </message>
    <message>
        <source>Destination</source>
        <translation>Hedef</translation>
    </message>
    <message>
        <source>Change folder…</source>
        <translation>Klasörü değiştir…</translation>
    </message>
    <message>
        <source>Cancel</source>
        <translation>İptal</translation>
    </message>
    <message>
        <source>Exported</source>
        <translation>Dışa aktarıldı</translation>
    </message>
    <message>
        <source>Open folder</source>
        <translation>Klasörü aç</translation>
    </message>
    <message>
        <source>%1 improved, %2 regressed</source>
        <translation>%1 iyileşen, %2 gerileyen</translation>
    </message>
    <message>
        <source>License unknown</source>
        <translation>Lisans bilinmiyor</translation>
    </message>
    <message>
        <source>%1 rows</source>
        <translation>%1 satır</translation>
    </message>
    <message>
        <source>vs previous version</source>
        <translation>önceki versiyona göre</translation>
    </message>
    <message>
        <source>vs the base model</source>
        <translation>temel modele göre</translation>
    </message>
    <message>
        <source>The base model&apos;s license (%1) also applies to the exported model. Check it before sharing the model.</source>
        <translation>Temel modelin lisansı (%1) dışa aktarılan model için de geçerlidir. Modeli paylaşmadan önce kontrol edin.</translation>
    </message>
    <message>
        <source>The base model&apos;s license is unknown. Check it before sharing the model.</source>
        <translation>Temel modelin lisansı bilinmiyor. Modeli paylaşmadan önce kontrol edin.</translation>
    </message>
    <message>
        <source>Choose where to save exports</source>
        <translation>Dışa aktarımların kaydedileceği yeri seçin</translation>
    </message>
    <message>
        <source>Cancelling…</source>
        <translation>İptal ediliyor…</translation>
    </message>
    <message>
        <source>Merging the model… %1</source>
        <translation>Model birleştiriliyor… %1</translation>
    </message>
    <message>
        <source>Copying the adapter… %1</source>
        <translation>Adaptör kopyalanıyor… %1</translation>
    </message>
    <message>
        <source>merged model</source>
        <translation>birleştirilmiş model</translation>
    </message>
    <message>
        <source>%1 of %2 · %3 files · %4</source>
        <translation>%2 · %1 · %3 dosya · %4</translation>
    </message>
</context>
<context>
    <name>HubDatasetDialog</name>
    <message>
        <source>Dataset from Hugging Face</source>
        <translation>Hugging Face&apos;ten veri seti</translation>
    </message>
    <message>
        <source>The dataset is downloaded from huggingface.co into this project&apos;s data folder, with a note of its exact version and license. Training then uses that local copy.</source>
        <translation>Veri seti huggingface.co&apos;dan bu projenin data klasörüne, tam sürümü ve lisansıyla birlikte indirilir. Eğitim bu yerel kopyayı kullanır.</translation>
    </message>
    <message>
        <source>optional</source>
        <translation>isteğe bağlı</translation>
    </message>
    <message>
        <source>Dataset</source>
        <translation>Veri seti</translation>
    </message>
    <message>
        <source>Split</source>
        <translation>Bölüm</translation>
    </message>
    <message>
        <source>Subset</source>
        <translation>Alt küme</translation>
    </message>
    <message>
        <source>Cancel</source>
        <translation>İptal</translation>
    </message>
    <message>
        <source>Download</source>
        <translation>İndir</translation>
    </message>
    <message>
        <source>Enter a dataset ID like org/name, and a split such as train.</source>
        <translation>org/ad biçiminde bir veri seti ID&apos;si ve train gibi bir bölüm girin.</translation>
    </message>
</context>
<context>
    <name>HubDialog</name>
    <message>
        <source>Team server</source>
        <translation>Takım sunucusu</translation>
    </message>
    <message>
        <source>Connect to your organization&apos;s Tunehive Hub to share activity and training progress with your team. Only metadata is shared: never datasets, prompts, answers or file paths.</source>
        <translation>Etkinliğinizi ve eğitim ilerlemesini takımınızla paylaşmak için kurumunuzun Tunehive Hub&apos;ına bağlanın. Yalnızca üst veri paylaşılır: veri setleri, promptlar, cevaplar ve dosya yolları asla paylaşılmaz.</translation>
    </message>
    <message>
        <source>Address</source>
        <translation>Adres</translation>
    </message>
    <message>
        <source>Token</source>
        <translation>Token</translation>
    </message>
    <message>
        <source>Saved (%1)</source>
        <translation>Kayıtlı (%1)</translation>
    </message>
    <message>
        <source>From your Hub admin</source>
        <translation>Hub yöneticinizden alın</translation>
    </message>
    <message>
        <source>CA certificate (optional)</source>
        <translation>CA sertifikası (isteğe bağlı)</translation>
    </message>
    <message>
        <source>Only if your Hub admin gave you one (a .pem file)</source>
        <translation>Yalnızca Hub yöneticiniz verdiyse (bir .pem dosyası)</translation>
    </message>
    <message>
        <source>Choose…</source>
        <translation>Seç…</translation>
    </message>
    <message>
        <source>Disconnect</source>
        <translation>Bağlantıyı kes</translation>
    </message>
    <message>
        <source>Cancel</source>
        <translation>İptal</translation>
    </message>
    <message>
        <source>Connect</source>
        <translation>Bağlan</translation>
    </message>
    <message>
        <source>CA certificate</source>
        <translation>CA sertifikası</translation>
    </message>
    <message>
        <source>Certificates (*.pem *.crt *.cer)</source>
        <translation>Sertifikalar (*.pem *.crt *.cer)</translation>
    </message>
    <message>
        <source>Enter an address starting with http:// or https://, and a token.</source>
        <translation>http:// ya da https:// ile başlayan bir adres ve bir token girin.</translation>
    </message>
    <message>
        <source>Checking…</source>
        <translation>Kontrol ediliyor…</translation>
    </message>
</context>
<context>
    <name>HubTab</name>
    <message>
        <source>Team</source>
        <translation>Takım</translation>
    </message>
    <message>
        <source>Training servers</source>
        <translation>Eğitim sunucuları</translation>
    </message>
    <message>
        <source>Team server settings…</source>
        <translation>Takım sunucusu ayarları…</translation>
    </message>
    <message>
        <source>Not connected to a team server. Events stay on this computer.</source>
        <translation>Bir takım sunucusuna bağlı değil. Etkinlikler bu bilgisayarda kalır.</translation>
    </message>
    <message>
        <source>Connected.</source>
        <translation>Bağlı.</translation>
    </message>
    <message>
        <source>The team server does not answer.</source>
        <translation>Takım sunucusu yanıt vermiyor.</translation>
    </message>
    <message>
        <source>Address</source>
        <translation>Adres</translation>
    </message>
    <message>
        <source>Signed in as</source>
        <translation>Giriş yapan</translation>
    </message>
    <message>
        <source>Role</source>
        <translation>Rol</translation>
    </message>
    <message>
        <source>online</source>
        <translation>çevrimiçi</translation>
    </message>
    <message>
        <source>offline</source>
        <translation>çevrimdışı</translation>
    </message>
    <message>
        <source>training %1</source>
        <translation>%1 eğitiliyor</translation>
    </message>
    <message>
        <source>%1 waiting</source>
        <translation>%1 bekliyor</translation>
    </message>
    <message>
        <source>None yet</source>
        <translation>Henüz yok</translation>
    </message>
</context>
<context>
    <name>KnowledgePage</name>
    <message>
        <source>Documents</source>
        <translation>Belgeler</translation>
    </message>
    <message>
        <source>Manuals, procedures and notes the assistant answers from. They are read and indexed on this computer; answers name the document and page they used.</source>
        <translation>Asistanın cevap verirken kullandığı kılavuzlar, prosedürler ve notlar. Bu bilgisayarda okunur ve dizinlenir; cevaplar kullandıkları belgeyi ve sayfayı belirtir.</translation>
    </message>
    <message>
        <source>Add documents…</source>
        <translation>Belge ekle…</translation>
    </message>
    <message>
        <source>Personal data…</source>
        <translation>Kişisel veri…</translation>
    </message>
    <message>
        <source>Find e-mail addresses, phone numbers, names and more, and mask them</source>
        <translation>E-posta adreslerini, telefon numaralarını, adları ve daha fazlasını bulun ve maskeleyin</translation>
    </message>
    <message>
        <source>Index</source>
        <translation>Dizinle</translation>
    </message>
    <message>
        <source>No documents yet</source>
        <translation>Henüz belge yok</translation>
    </message>
    <message>
        <source>Passages</source>
        <translation>Bölümler</translation>
    </message>
    <message>
        <source>Search index</source>
        <translation>Arama dizini</translation>
    </message>
    <message>
        <source>Document</source>
        <translation>Belge</translation>
    </message>
    <message>
        <source>Type</source>
        <translation>Tür</translation>
    </message>
    <message>
        <source>Pages</source>
        <translation>Sayfa</translation>
    </message>
    <message>
        <source>Added</source>
        <translation>Eklenme</translation>
    </message>
    <message>
        <source>Remove</source>
        <translation>Kaldır</translation>
    </message>
    <message>
        <source>Try a question</source>
        <translation>Bir soru deneyin</translation>
    </message>
    <message>
        <source>See which passages the assistant would be given for a question.</source>
        <translation>Bir soru için asistana hangi bölümlerin verileceğini görün.</translation>
    </message>
    <message>
        <source>For example: How often is the oil filter changed?</source>
        <translation>Örneğin: Yağ filtresi ne sıklıkla değiştirilir?</translation>
    </message>
    <message>
        <source>Search</source>
        <translation>Ara</translation>
    </message>
    <message>
        <source>#</source>
        <translation>#</translation>
    </message>
    <message>
        <source>The documents or their masking changed: index them again.</source>
        <translation>Belgeler ya da maskelemeleri değişti: yeniden dizinleyin.</translation>
    </message>
    <message>
        <source>Add PDF, Word (.docx), text files or logs (.log, .jsonl). The assistant will answer from them and say where each answer comes from.</source>
        <translation>PDF, Word (.docx), metin dosyaları ya da loglar (.log, .jsonl) ekleyin. Asistan bunlardan cevap verir ve her cevabın nereden geldiğini söyler.</translation>
    </message>
    <message>
        <source>Page or lines</source>
        <translation>Sayfa ya da satırlar</translation>
    </message>
    <message>
        <source>Score</source>
        <translation>Skor</translation>
    </message>
    <message>
        <source>Passage</source>
        <translation>Bölüm</translation>
    </message>
    <message>
        <source>%1 pages</source>
        <translation>%1 sayfa</translation>
    </message>
    <message>
        <source>Not built</source>
        <translation>Oluşturulmadı</translation>
    </message>
    <message>
        <source>Index the documents to use them.</source>
        <translation>Kullanmak için belgeleri dizinleyin.</translation>
    </message>
    <message>
        <source>Out of date</source>
        <translation>Güncel değil</translation>
    </message>
    <message>
        <source>Up to date</source>
        <translation>Güncel</translation>
    </message>
    <message>
        <source>Knowledge version %1</source>
        <translation>Bilgi versiyonu %1</translation>
    </message>
    <message>
        <source>Personal data masked (%1)</source>
        <translation>Kişisel veriler maskeleniyor (%1)</translation>
    </message>
    <message>
        <source>Text</source>
        <translation>Metin</translation>
    </message>
    <message>
        <source>Log</source>
        <translation>Log</translation>
    </message>
    <message>
        <source>Scanned PDF</source>
        <translation>Taranmış PDF</translation>
    </message>
    <message>
        <source>PDF, %1 scanned pages</source>
        <translation>PDF, %1 taranmış sayfa</translation>
    </message>
    <message>
        <source>Scanned pages read with OCR (%1, languages %2)</source>
        <translation>Taranmış sayfalar OCR ile okundu (%1, diller: %2)</translation>
    </message>
    <message>
        <source>Indexing… %1 of %2 passages</source>
        <translation>Dizinleniyor… %2 bölümün %1 tanesi</translation>
    </message>
    <message>
        <source>Reading the scanned pages of %1 (OCR)… %2 of %3</source>
        <translation>%1 belgesinin taranmış sayfaları okunuyor (OCR)… %2 / %3</translation>
    </message>
    <message>
        <source>line %1</source>
        <translation>satır %1</translation>
    </message>
    <message>
        <source>lines %1-%2</source>
        <translation>satır %1-%2</translation>
    </message>
    <message>
        <source>Add documents</source>
        <translation>Belge ekle</translation>
    </message>
    <message>
        <source>Documents (%1);;All files (*)</source>
        <translation>Belgeler (%1);;Tüm dosyalar (*)</translation>
    </message>
</context>
<context>
    <name>LabelingPage</name>
    <message>
        <source>Labels</source>
        <translation>Etiketler</translation>
    </message>
    <message>
        <source>Give texts labels: in a table, or one by one with number keys. Labels already in the file are kept, and new labels can be added at any time. A local model suggests labels from the ones you gave.</source>
        <translation>Metinlere etiket verin: tabloda ya da rakam tuşlarıyla tek tek. Dosyadaki etiketler korunur, istediğiniz zaman yeni etiket ekleyebilirsiniz. Yerel bir model, verdiğiniz etiketlerden yola çıkarak öneri yapar.</translation>
    </message>
    <message>
        <source>Label a file…</source>
        <translation>Dosya etiketle…</translation>
    </message>
    <message>
        <source>Nothing to label yet</source>
        <translation>Henüz etiketlenecek bir şey yok</translation>
    </message>
    <message>
        <source>Choose a JSONL, CSV or Parquet file with a text column. It may be labeled, partly labeled or not labeled at all.</source>
        <translation>Metin sütunu olan bir JSONL, CSV ya da Parquet dosyası seçin. Etiketli, kısmen etiketli ya da hiç etiketsiz olabilir.</translation>
    </message>
    <message>
        <source>Suggest labels</source>
        <translation>Etiket öner</translation>
    </message>
    <message>
        <source>Suggest a label for every unlabeled text from the labeled ones (local).</source>
        <translation>Etiketli metinlerden yola çıkarak her etiketsiz metne bir etiket önerir (yerel).</translation>
    </message>
    <message>
        <source>Use labels</source>
        <translation>Etiketleri kullan</translation>
    </message>
    <message>
        <source>Save the labeled texts as a training dataset and an eval set.</source>
        <translation>Etiketli metinleri bir eğitim veri seti ve bir değerlendirme seti olarak kaydeder.</translation>
    </message>
    <message>
        <source>Table</source>
        <translation>Tablo</translation>
    </message>
    <message>
        <source>Quick labeling</source>
        <translation>Hızlı etiketleme</translation>
    </message>
    <message>
        <source>Label set</source>
        <translation>Etiket seti</translation>
    </message>
    <message>
        <source>Add</source>
        <translation>Ekle</translation>
    </message>
    <message>
        <source>Rename</source>
        <translation>Yeniden adlandır</translation>
    </message>
    <message>
        <source>Merge into…</source>
        <translation>Birleştir…</translation>
    </message>
    <message>
        <source>Delete</source>
        <translation>Sil</translation>
    </message>
    <message>
        <source>Show</source>
        <translation>Göster</translation>
    </message>
    <message>
        <source>#</source>
        <translation>#</translation>
    </message>
    <message>
        <source>Text</source>
        <translation>Metin</translation>
    </message>
    <message>
        <source>Label</source>
        <translation>Etiket</translation>
    </message>
    <message>
        <source>Suggested</source>
        <translation>Önerilen</translation>
    </message>
    <message>
        <source>By</source>
        <translation>Veren</translation>
    </message>
    <message>
        <source>Give this label</source>
        <translation>Bu etiketi ver</translation>
    </message>
    <message>
        <source>Accept suggestions</source>
        <translation>Önerileri kabul et</translation>
    </message>
    <message>
        <source>Remove label</source>
        <translation>Etiketi kaldır</translation>
    </message>
    <message>
        <source>Skip (S)</source>
        <translation>Atla (S)</translation>
    </message>
    <message>
        <source>Undo (Backspace)</source>
        <translation>Geri al (Backspace)</translation>
    </message>
    <message>
        <source>Accept suggestion (Enter)</source>
        <translation>Öneriyi kabul et (Enter)</translation>
    </message>
    <message>
        <source>%1 · %2</source>
        <translation>%1 · %2</translation>
    </message>
    <message>
        <source>All texts</source>
        <translation>Tüm metinler</translation>
    </message>
    <message>
        <source>Without a label</source>
        <translation>Etiketsiz olanlar</translation>
    </message>
    <message>
        <source>With a label</source>
        <translation>Etiketli olanlar</translation>
    </message>
    <message>
        <source>Label: %1</source>
        <translation>Etiket: %1</translation>
    </message>
    <message>
        <source>the file</source>
        <translation>dosya</translation>
    </message>
    <message>
        <source>%1 of %2 texts are labeled. Texts from %3, column %4.</source>
        <translation>%2 metnin %1 tanesi etiketli. Metinler %3 dosyasının %4 sütunundan.</translation>
    </message>
    <message>
        <source>%1 of %2 labeled</source>
        <translation>Etiketlenen: %1 / %2</translation>
    </message>
    <message>
        <source>Every text is labeled or skipped.</source>
        <translation>Tüm metinler etiketlendi ya da atlandı.</translation>
    </message>
    <message>
        <source>Choose a file to label.</source>
        <translation>Etiketlemek için bir dosya seçin.</translation>
    </message>
    <message>
        <source>Suggested: %1 (sure: %2)</source>
        <translation>Öneri: %1 (eminlik: %2)</translation>
    </message>
    <message>
        <source>Press a number to give its label.</source>
        <translation>Etiket vermek için bir rakama basın.</translation>
    </message>
    <message>
        <source>New label</source>
        <translation>Yeni etiket</translation>
    </message>
    <message>
        <source>Label name</source>
        <translation>Etiket adı</translation>
    </message>
    <message>
        <source>Rename label</source>
        <translation>Etiketi yeniden adlandır</translation>
    </message>
    <message>
        <source>New name for %1</source>
        <translation>%1 için yeni ad</translation>
    </message>
    <message>
        <source>Merge labels</source>
        <translation>Etiketleri birleştir</translation>
    </message>
    <message>
        <source>Move every text labeled %1 to:</source>
        <translation>%1 etiketli tüm metinleri şuraya taşı:</translation>
    </message>
    <message>
        <source>Choose a file to label</source>
        <translation>Etiketlenecek dosyayı seçin</translation>
    </message>
    <message>
        <source>Datasets (*.jsonl *.csv *.parquet);;All files (*)</source>
        <translation>Veri setleri (*.jsonl *.csv *.parquet);;Tüm dosyalar (*)</translation>
    </message>
</context>
<context>
    <name>LatestRunCard</name>
    <message>
        <source>Latest run</source>
        <translation>Son eğitim</translation>
    </message>
    <message>
        <source>Try it</source>
        <translation>Dene</translation>
    </message>
    <message>
        <source>Evaluate</source>
        <translation>Değerlendir</translation>
    </message>
    <message>
        <source>Run again</source>
        <translation>Tekrar eğit</translation>
    </message>
    <message>
        <source>A new run with this run&apos;s dataset, model and settings</source>
        <translation>Bu eğitimin veri seti, modeli ve ayarlarıyla yeni bir eğitim</translation>
    </message>
    <message>
        <source>Open</source>
        <translation>Aç</translation>
    </message>
    <message>
        <source>started %1</source>
        <translation>%1 başladı</translation>
    </message>
    <message>
        <source>loss %1</source>
        <translation>loss %1</translation>
    </message>
    <message>
        <source>%1% · step %2 / %3</source>
        <translation>%%1 · adım %2 / %3</translation>
    </message>
    <message>
        <source>about %1 left</source>
        <translation>yaklaşık %1 kaldı</translation>
    </message>
</context>
<context>
    <name>LossChart</name>
    <message>
        <source>Loss</source>
        <translation>Kayıp</translation>
    </message>
    <message>
        <source>Train</source>
        <translation>Eğitim</translation>
    </message>
    <message>
        <source>Validation</source>
        <translation>Doğrulama</translation>
    </message>
    <message>
        <source>Step</source>
        <translation>Adım</translation>
    </message>
</context>
<context>
    <name>MainWindow</name>
    <message>
        <source>That project name can&apos;t be used.</source>
        <translation>Bu proje adı kullanılamaz.</translation>
    </message>
    <message>
        <source>Create your first assistant</source>
        <translation>İlk asistanınızı oluşturun</translation>
    </message>
    <message>
        <source>An assistant groups the runs and versions for one job.</source>
        <translation>Bir asistan, tek bir iş için yapılan çalışmaları ve sürümleri bir arada tutar.</translation>
    </message>
    <message>
        <source>The settings of this run could not be read.</source>
        <translation>Bu eğitimin ayarları okunamadı.</translation>
    </message>
    <message>
        <source>The settings of run %1 are loaded. Change what you want to try, then start.</source>
        <translation>%1 eğitiminin ayarları yüklendi. Denemek istediğinizi değiştirip başlatın.</translation>
    </message>
    <message>
        <source>Create an assistant first.</source>
        <translation>Önce bir asistan oluşturun.</translation>
    </message>
    <message>
        <source>estimated</source>
        <translation>tahmini</translation>
    </message>
    <message>
        <source>Opening the dataset…</source>
        <translation>Veri seti açılıyor…</translation>
    </message>
    <message>
        <source>Leave without saving?</source>
        <translation>Kaydetmeden çıkılsın mı?</translation>
    </message>
    <message>
        <source>Your changes to the dataset are not saved. The original file is unchanged.</source>
        <translation>Veri setindeki değişiklikleriniz kaydedilmedi. Orijinal dosya değişmedi.</translation>
    </message>
    <message>
        <source>Saved %1 rows to %2. Training will use the fixed file.</source>
        <translation>%1 satır %2 dosyasına kaydedildi. Eğitim düzeltilmiş dosyayı kullanacak.</translation>
    </message>
    <message>
        <source>Rated 👎 in Chat by %1 (%2).</source>
        <translation>Chat&apos;te %1 tarafından 👎 verildi (%2).</translation>
    </message>
    <message>
        <source>Comment: %1</source>
        <translation>Yorum: %1</translation>
    </message>
    <message>
        <source>%1 answers rated 👎 were added as rows to fix.</source>
        <translation>👎 alan %1 cevap düzeltilecek satır olarak eklendi.</translation>
    </message>
    <message>
        <source>No new answers rated 👎 for this assistant.</source>
        <translation>Bu asistan için 👎 alan yeni bir cevap yok.</translation>
    </message>
    <message>
        <source>Reading the documents…</source>
        <translation>Belgeler okunuyor…</translation>
    </message>
    <message>
        <source>Remove %1?</source>
        <translation>%1 kaldırılsın mı?</translation>
    </message>
    <message>
        <source>The assistant will no longer answer from this document. Versions made before keep their own copy of the index.</source>
        <translation>Asistan artık bu belgeden cevap vermeyecek. Daha önce oluşturulan versiyonlar dizinin kendi kopyalarını korur.</translation>
    </message>
    <message>
        <source>Loading the embedding model (downloaded once, about 470 MB)…</source>
        <translation>Gömme modeli yükleniyor (bir kez indirilir, yaklaşık 470 MB)…</translation>
    </message>
    <message>
        <source>I couldn&apos;t find the answer to this in the documents.</source>
        <translation>Bu sorunun cevabını belgelerde bulamadım.</translation>
    </message>
    <message>
        <source>Indexed %1 documents, %2 passages.</source>
        <translation>%1 belge, %2 bölüm dizinlendi.</translation>
    </message>
    <message>
        <source>Searching…</source>
        <translation>Aranıyor…</translation>
    </message>
    <message>
        <source>Publish %1?</source>
        <translation>%1 yayınlansın mı?</translation>
    </message>
    <message>
        <source>The team will use %1 from now on. The version published now is retired and can be published again later.</source>
        <translation>Takım bundan sonra %1 kullanacak. Şu an yayında olan versiyon emekliye ayrılır ve daha sonra yeniden yayınlanabilir.</translation>
    </message>
    <message>
        <source>%1 was sent to the team server.</source>
        <translation>%1 takım sunucusuna gönderildi.</translation>
    </message>
    <message>
        <source>%1 is approved.</source>
        <translation>%1 onaylandı.</translation>
    </message>
    <message>
        <source>%1 is rejected.</source>
        <translation>%1 reddedildi.</translation>
    </message>
    <message>
        <source>%1 is published.</source>
        <translation>%1 yayınlandı.</translation>
    </message>
    <message>
        <source>%1 is published again.</source>
        <translation>%1 yeniden yayınlandı.</translation>
    </message>
    <message>
        <source>Sending the run to the training server…</source>
        <translation>Run eğitim sunucusuna gönderiliyor…</translation>
    </message>
    <message>
        <source>The run is queued on the training server.</source>
        <translation>Run eğitim sunucusunda sıraya alındı.</translation>
    </message>
    <message>
        <source>Run %1 finished on the training server; its result is here.</source>
        <translation>%1 run&apos;ı eğitim sunucusunda bitti; sonucu bu bilgisayarda.</translation>
    </message>
    <message>
        <source>a server</source>
        <translation>bir sunucu</translation>
    </message>
    <message>
        <source>Dataset</source>
        <translation>Veri seti</translation>
    </message>
    <message>
        <source>Labels</source>
        <translation>Etiketler</translation>
    </message>
    <message>
        <source>Documents</source>
        <translation>Belgeler</translation>
    </message>
    <message>
        <source>Questions</source>
        <translation>Sorular</translation>
    </message>
    <message>
        <source>Base model</source>
        <translation>Temel model</translation>
    </message>
    <message>
        <source>Settings</source>
        <translation>Ayarlar</translation>
    </message>
    <message>
        <source>Training</source>
        <translation>Eğitim</translation>
    </message>
    <message>
        <source>Evaluation</source>
        <translation>Değerlendirme</translation>
    </message>
    <message>
        <source>Export</source>
        <translation>Dışa aktar</translation>
    </message>
    <message>
        <source>Publish</source>
        <translation>Yayınla</translation>
    </message>
    <message>
        <source>Reading the texts…</source>
        <translation>Metinler okunuyor…</translation>
    </message>
    <message>
        <source>Delete %1?</source>
        <translation>%1 silinsin mi?</translation>
    </message>
    <message>
        <source>%1 texts with this label will have no label. The history keeps it.</source>
        <translation>Bu etiketi taşıyan %1 metin etiketsiz kalacak. Geçmiş kaydı bunu saklar.</translation>
    </message>
    <message>
        <source>Saved %1 labeled texts for training and %2 for evaluation in the project&apos;s data folder. They are chosen as the dataset and the eval set.</source>
        <translation>%1 etiketli metin eğitim, %2 metin değerlendirme için projenin data klasörüne kaydedildi. Veri seti ve değerlendirme seti olarak seçildiler.</translation>
    </message>
    <message>
        <source>Loading the model (downloaded once)…</source>
        <translation>Model yükleniyor (bir kez indirilir)…</translation>
    </message>
    <message>
        <source>Writing questions failed: %1</source>
        <translation>Soru yazma başarısız oldu: %1</translation>
    </message>
    <message>
        <source>Writing questions failed</source>
        <translation>Soru yazma başarısız oldu</translation>
    </message>
    <message>
        <source>Stopped. The questions written so far are kept.</source>
        <translation>Durduruldu. O ana kadar yazılan sorular saklandı.</translation>
    </message>
    <message>
        <source>Done. Review the questions below.</source>
        <translation>Bitti. Soruları aşağıda inceleyin.</translation>
    </message>
    <message>
        <source>Questions written</source>
        <translation>Sorular yazıldı</translation>
    </message>
    <message>
        <source>Review them: only approved questions are used.</source>
        <translation>İnceleyin: yalnızca onaylanan sorular kullanılır.</translation>
    </message>
    <message>
        <source>Choose a set of questions first.</source>
        <translation>Önce bir soru kümesi seçin.</translation>
    </message>
    <message>
        <source>Saved %1 training pairs and %2 evaluation questions in the project&apos;s data folder. They are chosen as the dataset and the eval set.</source>
        <translation>%1 eğitim çifti ve %2 değerlendirme sorusu projenin data klasörüne kaydedildi. Veri seti ve değerlendirme seti olarak seçildiler.</translation>
    </message>
    <message>
        <source>the documents</source>
        <translation>belgeler</translation>
    </message>
    <message>
        <source>Queued on the training server; it starts when a server is free.</source>
        <translation>Eğitim sunucusunda sırada; bir sunucu boşalınca başlayacak.</translation>
    </message>
    <message>
        <source>Finished on %1. Downloading the result…</source>
        <translation>%1 üzerinde bitti. Sonuç indiriliyor…</translation>
    </message>
    <message>
        <source>Cancelling on %1…</source>
        <translation>%1 üzerinde iptal ediliyor…</translation>
    </message>
    <message>
        <source>Training on %1. Studio can be closed; the run continues.</source>
        <translation>%1 üzerinde eğitiliyor. Studio kapatılabilir; run devam eder.</translation>
    </message>
    <message>
        <source>Tunehive is installed on %1</source>
        <translation>Tunehive %1 üzerine kuruldu</translation>
    </message>
    <message>
        <source>Choose it under Train on in the training settings.</source>
        <translation>Eğitim ayarlarında Eğitim yeri&apos;nden seçin.</translation>
    </message>
    <message>
        <source>Sending the run to %1…</source>
        <translation>Çalıştırma %1 sunucusuna gönderiliyor…</translation>
    </message>
    <message>
        <source>The run is training on %1.</source>
        <translation>Çalıştırma %1 üzerinde eğitiliyor.</translation>
    </message>
    <message>
        <source>Run %1 stopped on %2</source>
        <translation>%1 eğitimi %2 üzerinde durdu</translation>
    </message>
    <message>
        <source>The training process on the server ended without a result.</source>
        <translation>Sunucudaki eğitim süreci sonuç vermeden bitti.</translation>
    </message>
    <message>
        <source>Run %1 finished on %2; its result is here.</source>
        <translation>%1 çalıştırması %2 üzerinde bitti; sonucu burada.</translation>
    </message>
    <message>
        <source>Can&apos;t reach %1 right now; trying again. The run continues on the server.</source>
        <translation>%1 şu anda erişilemiyor; yeniden deneniyor. Çalıştırma sunucuda sürüyor.</translation>
    </message>
    <message>
        <source>Training on %1 over SSH. Studio can be closed; the run continues.</source>
        <translation>SSH ile %1 üzerinde eğitiliyor. Studio kapatılabilir; çalıştırma sürer.</translation>
    </message>
    <message>
        <source>Run %1 finished on %2</source>
        <translation>%1 eğitimi %2 üzerinde bitti</translation>
    </message>
    <message>
        <source>Run %1 finished</source>
        <translation>%1 eğitimi bitti</translation>
    </message>
    <message>
        <source>Train loss %1. Try it or evaluate it in Studio.</source>
        <translation>Eğitim loss&apos;u %1. Studio&apos;da deneyin ya da değerlendirin.</translation>
    </message>
    <message>
        <source>Try it or evaluate it in Studio.</source>
        <translation>Studio&apos;da deneyin ya da değerlendirin.</translation>
    </message>
    <message>
        <source>Run %1 failed</source>
        <translation>%1 eğitimi başarısız oldu</translation>
    </message>
    <message>
        <source>peak during training</source>
        <translation>eğitim sırasındaki en yüksek</translation>
    </message>
    <message>
        <source>Evaluation failed: %1</source>
        <translation>Değerlendirme başarısız: %1</translation>
    </message>
    <message>
        <source>Evaluation failed</source>
        <translation>Değerlendirme başarısız oldu</translation>
    </message>
    <message>
        <source>Evaluation was cancelled.</source>
        <translation>Değerlendirme iptal edildi.</translation>
    </message>
    <message>
        <source>Evaluation finished.</source>
        <translation>Değerlendirme bitti.</translation>
    </message>
    <message>
        <source>Evaluation finished</source>
        <translation>Değerlendirme bitti</translation>
    </message>
    <message>
        <source>See which questions improved and which regressed.</source>
        <translation>Hangi soruların iyileştiğine, hangilerinin gerilediğine bakın.</translation>
    </message>
    <message>
        <source>Create %1 without training? The base model %2 will answer only from the assistant&apos;s documents. A version can&apos;t be changed or deleted later.

Compared with %3: %4 improved, %5 regressed, %6 unchanged.</source>
        <translation>%1 eğitim olmadan oluşturulsun mu? %2 temel modeli yalnızca asistanın belgelerinden cevap verecek. Versiyonlar sonradan değiştirilemez ve silinemez.

%3 ile karşılaştırma: %4 iyileşen, %5 gerileyen, %6 değişmeyen.</translation>
    </message>
    <message>
        <source>Create %1 from run %2? A version can&apos;t be changed or deleted later.

Compared with %3: %4 improved, %5 regressed, %6 unchanged.</source>
        <translation>%2 run&apos;ından %1 oluşturulsun mu? Versiyonlar sonradan değiştirilemez ve silinemez.

%3 ile karşılaştırma: %4 iyileşen, %5 gerileyen, %6 değişmeyen.</translation>
    </message>
    <message>
        <source>Create version</source>
        <translation>Versiyon oluştur</translation>
    </message>
    <message>
        <source>Version %1 created.</source>
        <translation>%1 versiyonu oluşturuldu.</translation>
    </message>
    <message>
        <source>Export failed: %1</source>
        <translation>Dışa aktarma başarısız: %1</translation>
    </message>
    <message>
        <source>Export failed</source>
        <translation>Dışa aktarma başarısız oldu</translation>
    </message>
    <message>
        <source>Export was cancelled.</source>
        <translation>Dışa aktarma iptal edildi.</translation>
    </message>
    <message>
        <source>Export finished.</source>
        <translation>Dışa aktarma bitti.</translation>
    </message>
    <message>
        <source>Export finished</source>
        <translation>Dışa aktarma bitti</translation>
    </message>
    <message>
        <source>The model files are ready.</source>
        <translation>Model dosyaları hazır.</translation>
    </message>
    <message>
        <source>A training run is in progress. Wait for it to finish first.</source>
        <translation>Bir eğitim sürüyor. Önce bitmesini bekleyin.</translation>
    </message>
    <message>
        <source>An evaluation is running. Wait for it to finish first.</source>
        <translation>Bir değerlendirme sürüyor. Önce bitmesini bekleyin.</translation>
    </message>
    <message>
        <source>An export is running. Wait for it to finish first.</source>
        <translation>Bir dışa aktarma sürüyor. Önce bitmesini bekleyin.</translation>
    </message>
    <message>
        <source>Questions are being written. Wait for it to finish first.</source>
        <translation>Sorular yazılıyor. Önce bitmesini bekleyin.</translation>
    </message>
    <message>
        <source>This assistant has no finished run yet.</source>
        <translation>Bu asistanın henüz bitmiş bir eğitimi yok.</translation>
    </message>
    <message>
        <source>This assistant has no runs yet.</source>
        <translation>Bu asistanın henüz eğitimi yok.</translation>
    </message>
    <message>
        <source>Open project…</source>
        <translation>Proje aç…</translation>
    </message>
    <message>
        <source>Switch light / dark theme</source>
        <translation>Açık / koyu temaya geç</translation>
    </message>
    <message>
        <source>Create project…</source>
        <translation>Proje oluştur…</translation>
    </message>
    <message>
        <source>Go to</source>
        <translation>Git</translation>
    </message>
    <message>
        <source>Run</source>
        <translation>Eğitim</translation>
    </message>
    <message>
        <source>Tools</source>
        <translation>Araçlar</translation>
    </message>
    <message>
        <source>Training settings</source>
        <translation>Eğitim ayarları</translation>
    </message>
    <message>
        <source>New run</source>
        <translation>Yeni eğitim</translation>
    </message>
    <message>
        <source>Open the latest run</source>
        <translation>Son eğitimi aç</translation>
    </message>
    <message>
        <source>Try the latest finished run</source>
        <translation>Son bitmiş eğitimi dene</translation>
    </message>
    <message>
        <source>Evaluate the latest finished run</source>
        <translation>Son bitmiş eğitimi değerlendir</translation>
    </message>
    <message>
        <source>Run again with the latest run&apos;s settings</source>
        <translation>Son eğitimin ayarlarıyla tekrar eğit</translation>
    </message>
    <message>
        <source>Compare runs</source>
        <translation>Eğitimleri karşılaştır</translation>
    </message>
    <message>
        <source>Home</source>
        <translation>Ana sayfa</translation>
    </message>
    <message>
        <source>Prepare</source>
        <translation>Hazırla</translation>
    </message>
    <message>
        <source>Results</source>
        <translation>Sonuçlar</translation>
    </message>
    <message>
        <source>Cancel training</source>
        <translation>Eğitimi iptal et</translation>
    </message>
    <message>
        <source>Open run %1 (%2)</source>
        <translation>%1 eğitimini aç (%2)</translation>
    </message>
    <message>
        <source>Assistant</source>
        <translation>Asistan</translation>
    </message>
    <message>
        <source>Switch to %1</source>
        <translation>%1 asistanına geç</translation>
    </message>
    <message>
        <source>New assistant…</source>
        <translation>Yeni asistan…</translation>
    </message>
    <message>
        <source>Connect a server…</source>
        <translation>Sunucu bağla…</translation>
    </message>
    <message>
        <source>Team server (Hub)…</source>
        <translation>Takım sunucusu (Hub)…</translation>
    </message>
    <message>
        <source>System info</source>
        <translation>Sistem bilgileri</translation>
    </message>
    <message>
        <source>Turn off developer mode</source>
        <translation>Geliştirici modunu kapat</translation>
    </message>
    <message>
        <source>Turn on developer mode</source>
        <translation>Geliştirici modunu aç</translation>
    </message>
    <message>
        <source>Turn off desktop notifications</source>
        <translation>Masaüstü bildirimlerini kapat</translation>
    </message>
    <message>
        <source>Turn on desktop notifications</source>
        <translation>Masaüstü bildirimlerini aç</translation>
    </message>
    <message>
        <source>Reload the project</source>
        <translation>Projeyi yeniden yükle</translation>
    </message>
    <message>
        <source>Look at the tokens</source>
        <translation>Token&apos;lara bak</translation>
    </message>
    <message>
        <source>Your name is updated on the team server.</source>
        <translation>Adınız takım sunucusunda da güncellendi.</translation>
    </message>
    <message>
        <source>Your name is saved here; the team server could not be updated: %1</source>
        <translation>Adınız bu bilgisayarda kaydedildi; takım sunucusu güncellenemedi: %1</translation>
    </message>
    <message>
        <source>Wait until the running job finishes (or cancel it), then update.</source>
        <translation>Çalışan iş bitene kadar bekleyin (ya da iptal edin), sonra güncelleyin.</translation>
    </message>
    <message>
        <source>Connected to %1. Choose it under &quot;Train on&quot; in a new run.</source>
        <translation>%1 bağlandı. Yeni bir eğitimde &quot;Eğitim yeri&quot; altından seçin.</translation>
    </message>
    <message>
        <source>That name can&apos;t be used. Avoid slashes and leading dots.</source>
        <translation>Bu ad kullanılamaz. Eğik çizgi ve baştaki noktadan kaçının.</translation>
    </message>
    <message>
        <source>Training is running</source>
        <translation>Eğitim devam ediyor</translation>
    </message>
    <message>
        <source>Training stops when Studio closes. Cancel the run and quit? The run is kept as cancelled.</source>
        <translation>Studio kapanınca eğitim durur. Çalışma iptal edilip çıkılsın mı? Çalışma, iptal edildi olarak saklanır.</translation>
    </message>
    <message>
        <source>Evaluation is running</source>
        <translation>Değerlendirme sürüyor</translation>
    </message>
    <message>
        <source>Evaluation stops when Studio closes. Cancel it and quit?</source>
        <translation>Studio kapanınca değerlendirme durur. İptal edip çıkılsın mı?</translation>
    </message>
    <message>
        <source>Questions are being written</source>
        <translation>Sorular yazılıyor</translation>
    </message>
    <message>
        <source>Writing stops when Studio closes; the questions written so far are kept. Stop it and quit?</source>
        <translation>Studio kapanınca yazma durur; o ana kadar yazılan sorular saklanır. Durdurup çıkılsın mı?</translation>
    </message>
    <message>
        <source>Export is running</source>
        <translation>Dışa aktarma sürüyor</translation>
    </message>
    <message>
        <source>The export stops when Studio closes and its folder is removed. Cancel it and quit?</source>
        <translation>Studio kapanınca dışa aktarma durur ve klasörü silinir. İptal edip çıkılsın mı?</translation>
    </message>
</context>
<context>
    <name>MemoryPanel</name>
    <message>
        <source>Estimated GPU memory</source>
        <translation>Tahmini GPU belleği</translation>
    </message>
    <message>
        <source>No CUDA GPU, so this cannot be checked against a limit.</source>
        <translation>CUDA&apos;lı bir GPU yok, bu yüzden bir sınıra göre kontrol edilemiyor.</translation>
    </message>
    <message>
        <source>%1 of %2</source>
        <translation>%1 / %2</translation>
    </message>
    <message>
        <source>Should fit.</source>
        <translation>Sığması beklenir.</translation>
    </message>
    <message>
        <source>Tight: it may run out of memory.</source>
        <translation>Sınırda: bellek yetmeyebilir.</translation>
    </message>
    <message>
        <source>Likely too large. Try a smaller batch, a shorter max length or QLoRA.</source>
        <translation>Muhtemelen çok büyük. Daha küçük bir batch, daha kısa bir maks. uzunluk ya da QLoRA deneyin.</translation>
    </message>
</context>
<context>
    <name>ModelStep</name>
    <message>
        <source>Model</source>
        <translation>Model</translation>
    </message>
    <message>
        <source>The base model to fine-tune. Only its configuration and size are read now.</source>
        <translation>İnce ayar yapılacak temel model. Şimdilik yalnızca yapılandırması ve boyutu okunur.</translation>
    </message>
    <message>
        <source>Suggested for small GPUs</source>
        <translation>Küçük GPU&apos;lar için öneriler</translation>
    </message>
    <message>
        <source>needs Hugging Face access</source>
        <translation>Hugging Face erişimi gerekir</translation>
    </message>
    <message>
        <source>Or enter a model</source>
        <translation>Ya da bir model girin</translation>
    </message>
    <message>
        <source>org/model-name</source>
        <translation>kurum/model-adi</translation>
    </message>
    <message>
        <source>Local folder…</source>
        <translation>Yerel klasör…</translation>
    </message>
    <message>
        <source>Check</source>
        <translation>Kontrol et</translation>
    </message>
    <message>
        <source>Base model</source>
        <translation>Temel model</translation>
    </message>
    <message>
        <source>Parameters</source>
        <translation>Parametre</translation>
    </message>
    <message>
        <source>License</source>
        <translation>Lisans</translation>
    </message>
    <message>
        <source>Continue to training</source>
        <translation>Eğitime geç</translation>
    </message>
    <message>
        <source>Detecting the GPU…</source>
        <translation>GPU algılanıyor…</translation>
    </message>
    <message>
        <source>Enter a model ID or choose a folder.</source>
        <translation>Bir model kimliği girin ya da bir klasör seçin.</translation>
    </message>
    <message>
        <source>Choose a model folder</source>
        <translation>Bir model klasörü seçin</translation>
    </message>
    <message>
        <source>Reading %1…</source>
        <translation>%1 okunuyor…</translation>
    </message>
    <message>
        <source>%1 billion</source>
        <translation>%1 milyar</translation>
    </message>
    <message>
        <source>%1 layers</source>
        <translation>%1 katman</translation>
    </message>
    <message>
        <source>Unknown</source>
        <translation>Bilinmiyor</translation>
    </message>
</context>
<context>
    <name>NewAssistantDialog</name>
    <message>
        <source>New assistant</source>
        <translation>Yeni asistan</translation>
    </message>
    <message>
        <source>Task template</source>
        <translation>Görev şablonu</translation>
    </message>
    <message>
        <source>No template</source>
        <translation>Şablon yok</translation>
    </message>
    <message>
        <source>Name</source>
        <translation>Ad</translation>
    </message>
    <message>
        <source>Maintenance manual assistant</source>
        <translation>Bakım el kitabı asistanı</translation>
    </message>
    <message>
        <source>Description (optional)</source>
        <translation>Açıklama (isteğe bağlı)</translation>
    </message>
    <message>
        <source>Answers technicians&apos; questions about compressor maintenance.</source>
        <translation>Teknisyenlerin kompresör bakımıyla ilgili sorularını yanıtlar.</translation>
    </message>
    <message>
        <source>Cancel</source>
        <translation>İptal</translation>
    </message>
    <message>
        <source>Create assistant</source>
        <translation>Asistan oluştur</translation>
    </message>
    <message>
        <source>Start empty: set up the documents, training and evaluation yourself.</source>
        <translation>Boş başla: belgeleri, eğitimi ve değerlendirmeyi kendin ayarla.</translation>
    </message>
    <message>
        <source>Enter a name for the assistant.</source>
        <translation>Asistan için bir ad girin.</translation>
    </message>
</context>
<context>
    <name>OverviewPage</name>
    <message>
        <source>New run</source>
        <translation>Yeni çalışma</translation>
    </message>
    <message>
        <source>Latest version</source>
        <translation>Son sürüm</translation>
    </message>
    <message>
        <source>Base model</source>
        <translation>Temel model</translation>
    </message>
    <message>
        <source>Runs</source>
        <translation>Çalışmalar</translation>
    </message>
    <message>
        <source>Versions</source>
        <translation>Sürümler</translation>
    </message>
    <message>
        <source>Version</source>
        <translation>Sürüm</translation>
    </message>
    <message>
        <source>Created</source>
        <translation>Oluşturulma</translation>
    </message>
    <message>
        <source>Run</source>
        <translation>Çalışma</translation>
    </message>
    <message>
        <source>Val loss</source>
        <translation>Doğrulama kaybı</translation>
    </message>
    <message>
        <source>Compared with</source>
        <translation>Karşılaştırılan</translation>
    </message>
    <message>
        <source>Improved</source>
        <translation>İyileşen</translation>
    </message>
    <message>
        <source>Regressed</source>
        <translation>Gerileyen</translation>
    </message>
    <message>
        <source>Unchanged</source>
        <translation>Değişmeyen</translation>
    </message>
    <message>
        <source>No versions yet</source>
        <translation>Henüz sürüm yok</translation>
    </message>
    <message>
        <source>Train a run and evaluate it, or evaluate a base model with the assistant&apos;s documents. Then turn the evaluation into a version.</source>
        <translation>Bir run eğitip değerlendirin ya da bir temel modeli asistanın belgeleriyle değerlendirin. Sonra değerlendirmeyi bir versiyona dönüştürün.</translation>
    </message>
    <message>
        <source>Double-click a version to see its evaluation</source>
        <translation>Değerlendirmesini görmek için bir versiyona çift tıklayın</translation>
    </message>
    <message>
        <source>Started</source>
        <translation>Başlangıç</translation>
    </message>
    <message>
        <source>Status</source>
        <translation>Durum</translation>
    </message>
    <message>
        <source>Method</source>
        <translation>Yöntem</translation>
    </message>
    <message>
        <source>Steps</source>
        <translation>Adımlar</translation>
    </message>
    <message>
        <source>Final loss</source>
        <translation>Son kayıp</translation>
    </message>
    <message>
        <source>Start your first run</source>
        <translation>İlk çalışmanızı başlatın</translation>
    </message>
    <message>
        <source>Pick a dataset and a base model to fine-tune this assistant.</source>
        <translation>Bu asistanı ince ayarlamak için bir veri seti ve bir temel model seçin.</translation>
    </message>
    <message>
        <source>Double-click a run to open it</source>
        <translation>Açmak için bir çalışmaya çift tıklayın</translation>
    </message>
    <message>
        <source>Created %1</source>
        <translation>%1 oluşturuldu</translation>
    </message>
    <message>
        <source>val loss %1</source>
        <translation>doğrulama kaybı %1</translation>
    </message>
    <message>
        <source>no validation</source>
        <translation>doğrulama yok</translation>
    </message>
    <message>
        <source>Documents only</source>
        <translation>Yalnızca belgeler</translation>
    </message>
    <message>
        <source>None yet</source>
        <translation>Henüz yok</translation>
    </message>
    <message>
        <source>%1 finished</source>
        <translation>%1 tamamlandı</translation>
    </message>
    <message>
        <source>previous version</source>
        <translation>önceki sürüm</translation>
    </message>
    <message>
        <source>base model</source>
        <translation>temel model</translation>
    </message>
</context>
<context>
    <name>PrivacyDialog</name>
    <message>
        <source>Personal data in %1</source>
        <translation>%1 içindeki kişisel veriler</translation>
    </message>
    <message>
        <source>What counts as personal data depends on the project, so nothing is masked until you choose it. Scan first: it only counts and shows examples. The passages are masked from the next indexing on, so the assistant never sees, quotes or writes questions about those values; the documents themselves never change.</source>
        <translation>Neyin kişisel veri sayılacağı projeye göre değişir, bu yüzden siz seçene kadar hiçbir şey maskelenmez. Önce tarayın: tarama yalnızca sayar ve örnek gösterir. Bölümler bir sonraki dizinlemeden itibaren maskelenir; böylece asistan bu değerleri hiç görmez, aktarmaz ve onlar hakkında soru yazmaz. Belgelerin kendisi hiç değişmez.</translation>
    </message>
    <message>
        <source>What counts as personal data depends on the project, so nothing is masked until you choose it. Scan first: it only counts and shows examples. The file itself never changes; a masked copy goes into the project&apos;s data folder.</source>
        <translation>Neyin kişisel veri sayılacağı projeye göre değişir, bu yüzden siz seçene kadar hiçbir şey maskelenmez. Önce tarayın: tarama yalnızca sayar ve örnek gösterir. Dosyanın kendisi hiç değişmez; maskelenmiş kopya projenin veri klasörüne yazılır.</translation>
    </message>
    <message>
        <source>Profile</source>
        <translation>Profil</translation>
    </message>
    <message>
        <source>New profile</source>
        <translation>Yeni profil</translation>
    </message>
    <message>
        <source>Name</source>
        <translation>Ad</translation>
    </message>
    <message>
        <source>For example: Support tickets</source>
        <translation>Örneğin: Destek talepleri</translation>
    </message>
    <message>
        <source>Where and what to look for</source>
        <translation>Nerede ve neye bakılacak</translation>
    </message>
    <message>
        <source>Columns</source>
        <translation>Sütunlar</translation>
    </message>
    <message>
        <source>Your own words: names, customer codes, one per line</source>
        <translation>Kendi kelimeleriniz: adlar, müşteri kodları, her satıra bir tane</translation>
    </message>
    <message>
        <source>The stand-in&apos;s name, as in [NAME]</source>
        <translation>Yerine yazılacak etiketin adı, [NAME] gibi</translation>
    </message>
    <message>
        <source>Your own pattern (a regular expression)</source>
        <translation>Kendi kalıbınız (düzenli ifade)</translation>
    </message>
    <message>
        <source>For example: ORD-[0-9]{6}</source>
        <translation>Örneğin: SIP-[0-9]{6}</translation>
    </message>
    <message>
        <source>The stand-in&apos;s name, as in [CODE]</source>
        <translation>Yerine yazılacak etiketin adı, [CODE] gibi</translation>
    </message>
    <message>
        <source>Never mask these values, one per line (such as your own address)</source>
        <translation>Bu değerleri hiç maskeleme, her satıra bir tane (örneğin kendi adresiniz)</translation>
    </message>
    <message>
        <source>Scan</source>
        <translation>Tara</translation>
    </message>
    <message>
        <source>What was found and what to do with it</source>
        <translation>Ne bulundu, ne yapılsın</translation>
    </message>
    <message>
        <source>Not scanned yet.</source>
        <translation>Henüz taranmadı.</translation>
    </message>
    <message>
        <source>Kind</source>
        <translation>Tür</translation>
    </message>
    <message>
        <source>Found</source>
        <translation>Bulunan</translation>
    </message>
    <message>
        <source>Rows</source>
        <translation>Satır</translation>
    </message>
    <message>
        <source>Passages</source>
        <translation>Bölümler</translation>
    </message>
    <message>
        <source>What to do</source>
        <translation>Ne yapılsın</translation>
    </message>
    <message>
        <source>Stand-in</source>
        <translation>Yerine</translation>
    </message>
    <message>
        <source>Examples (only shown here, never saved)</source>
        <translation>Örnekler (yalnızca burada gösterilir, hiç kaydedilmez)</translation>
    </message>
    <message>
        <source>Save profile</source>
        <translation>Profili kaydet</translation>
    </message>
    <message>
        <source>Stop masking the documents</source>
        <translation>Belgeleri maskelemeyi bırak</translation>
    </message>
    <message>
        <source>Close</source>
        <translation>Kapat</translation>
    </message>
    <message>
        <source>Write masked copy</source>
        <translation>Maskelenmiş kopyayı yaz</translation>
    </message>
    <message>
        <source>Mask in the documents</source>
        <translation>Belgelerde maskele</translation>
    </message>
    <message>
        <source>E-mail addresses</source>
        <translation>E-posta adresleri</translation>
    </message>
    <message>
        <source>Phone numbers</source>
        <translation>Telefon numaraları</translation>
    </message>
    <message>
        <source>Turkish ID numbers (checked)</source>
        <translation>T.C. kimlik numaraları (doğrulanmış)</translation>
    </message>
    <message>
        <source>IBANs (checked)</source>
        <translation>IBAN&apos;lar (doğrulanmış)</translation>
    </message>
    <message>
        <source>Card numbers (checked)</source>
        <translation>Kart numaraları (doğrulanmış)</translation>
    </message>
    <message>
        <source>IP addresses</source>
        <translation>IP adresleri</translation>
    </message>
    <message>
        <source>Web addresses</source>
        <translation>Web adresleri</translation>
    </message>
    <message>
        <source>Your words</source>
        <translation>Kelimeleriniz</translation>
    </message>
    <message>
        <source>Your pattern</source>
        <translation>Kalıbınız</translation>
    </message>
    <message>
        <source>Keep</source>
        <translation>Dokunma</translation>
    </message>
    <message>
        <source>Mask</source>
        <translation>Maskele</translation>
    </message>
    <message>
        <source>Leave out the passages</source>
        <translation>Bölümleri çıkar</translation>
    </message>
    <message>
        <source>Leave out the rows</source>
        <translation>Satırları çıkar</translation>
    </message>
    <message>
        <source>Numbered: %1</source>
        <translation>Numaralı: %1</translation>
    </message>
    <message>
        <source>Partly hidden</source>
        <translation>Kısmen gizli</translation>
    </message>
    <message>
        <source>The passages will be masked with “%1” from the next indexing on. Index the documents again to use it.</source>
        <translation>Bölümler bir sonraki dizinlemeden itibaren “%1” ile maskelenecek. Kullanmak için belgeleri yeniden dizinleyin.</translation>
    </message>
    <message>
        <source>The passages will no longer be masked. Index the documents again.</source>
        <translation>Bölümler artık maskelenmeyecek. Belgeleri yeniden dizinleyin.</translation>
    </message>
    <message>
        <source>%1 found values are on the never-mask list.</source>
        <translation>Bulunan değerlerden %1 tanesi maskelenmeyecekler listesinde.</translation>
    </message>
    <message>
        <source>Nothing found.</source>
        <translation>Hiçbir şey bulunmadı.</translation>
    </message>
    <message>
        <source>Row %1, %2</source>
        <translation>Satır %1, %2</translation>
    </message>
    <message>
        <source>Scanning…</source>
        <translation>Taranıyor…</translation>
    </message>
    <message>
        <source>%1 passages scanned: %2 values of %3 kinds found. Choose what to do with each.</source>
        <translation>%1 bölüm tarandı: %3 türde %2 değer bulundu. Her biri için ne yapılacağını seçin.</translation>
    </message>
    <message>
        <source>%1 passages scanned: nothing found.</source>
        <translation>%1 bölüm tarandı: hiçbir şey bulunmadı.</translation>
    </message>
    <message>
        <source>%1 rows scanned: %2 values of %3 kinds found. Choose what to do with each.</source>
        <translation>%1 satır tarandı: %3 türde %2 değer bulundu. Her biri için ne yapılacağını seçin.</translation>
    </message>
    <message>
        <source>%1 rows scanned: nothing found.</source>
        <translation>%1 satır tarandı: hiçbir şey bulunmadı.</translation>
    </message>
    <message>
        <source>Saved the profile “%1”.</source>
        <translation>“%1” profili kaydedildi.</translation>
    </message>
    <message>
        <source>Everything is set to Keep: choose what to mask or leave out first.</source>
        <translation>Her şey &quot;Dokunma&quot; olarak ayarlı: önce neyin maskeleneceğini ya da çıkarılacağını seçin.</translation>
    </message>
    <message>
        <source>Writing the masked copy…</source>
        <translation>Maskelenmiş kopya yazılıyor…</translation>
    </message>
    <message>
        <source>Wrote %1 to the data folder: %2 values masked, %3 of %4 rows left out. It is chosen as the dataset; the source file is unchanged.</source>
        <translation>%1 veri klasörüne yazıldı: %2 değer maskelendi, %4 satırdan %3 tanesi çıkarıldı. Veri seti olarak seçildi; kaynak dosya değişmedi.</translation>
    </message>
</context>
<context>
    <name>ProfileDialog</name>
    <message>
        <source>Your profile</source>
        <translation>Profiliniz</translation>
    </message>
    <message>
        <source>Your ID: %1</source>
        <translation>Kimliğiniz: %1</translation>
    </message>
    <message>
        <source>Display name</source>
        <translation>Görünen ad</translation>
    </message>
    <message>
        <source>What your teammates see. You can change it at any time: activity is recorded under your ID, not your name.</source>
        <translation>Takım arkadaşlarınızın gördüğü ad. İstediğiniz zaman değiştirebilirsiniz: etkinlikler adınızla değil kimliğinizle kaydedilir.</translation>
    </message>
    <message>
        <source>Avatar color</source>
        <translation>Avatar rengi</translation>
    </message>
    <message>
        <source>Team server</source>
        <translation>Takım sunucusu</translation>
    </message>
    <message>
        <source>Not connected. Your name stays on this computer.</source>
        <translation>Bağlı değil. Adınız bu bilgisayarda kalır.</translation>
    </message>
    <message>
        <source>Connected to %1. Your name is updated there too.</source>
        <translation>%1 sunucusuna bağlı. Adınız orada da güncellenir.</translation>
    </message>
    <message>
        <source>Connected to %1 as %2. Your name is updated there too.</source>
        <translation>%1 sunucusuna %2 olarak bağlı. Adınız orada da güncellenir.</translation>
    </message>
    <message>
        <source>Cancel</source>
        <translation>İptal</translation>
    </message>
    <message>
        <source>Save</source>
        <translation>Kaydet</translation>
    </message>
    <message>
        <source>Amber</source>
        <translation>Kehribar</translation>
    </message>
    <message>
        <source>Teal</source>
        <translation>Turkuaz</translation>
    </message>
    <message>
        <source>Blue</source>
        <translation>Mavi</translation>
    </message>
    <message>
        <source>Violet</source>
        <translation>Mor</translation>
    </message>
    <message>
        <source>Rose</source>
        <translation>Pembe</translation>
    </message>
    <message>
        <source>Green</source>
        <translation>Yeşil</translation>
    </message>
    <message>
        <source>Enter a display name.</source>
        <translation>Bir görünen ad girin.</translation>
    </message>
</context>
<context>
    <name>PublishPage</name>
    <message>
        <source>Publish</source>
        <translation>Yayınla</translation>
    </message>
    <message>
        <source>Share versions with the team. A reviewer approves a version, then publishes it; an earlier version can be published again at any time.</source>
        <translation>Versiyonları takımla paylaşın. Bir gözden geçiren versiyonu onaylar, sonra yayınlar; önceki bir versiyon istenildiği zaman yeniden yayınlanabilir.</translation>
    </message>
    <message>
        <source>Refresh</source>
        <translation>Yenile</translation>
    </message>
    <message>
        <source>Not connected to a team server</source>
        <translation>Bir takım sunucusuna bağlı değil</translation>
    </message>
    <message>
        <source>Connect to your team server in the top bar to submit and publish versions.</source>
        <translation>Versiyon gönderip yayınlamak için üst çubuktan takım sunucunuza bağlanın.</translation>
    </message>
    <message>
        <source>No versions yet</source>
        <translation>Henüz versiyon yok</translation>
    </message>
    <message>
        <source>Evaluate a run and turn it into a version; versions can be submitted.</source>
        <translation>Bir run&apos;ı değerlendirip versiyona dönüştürün; versiyonlar gönderilebilir.</translation>
    </message>
    <message>
        <source>Version</source>
        <translation>Versiyon</translation>
    </message>
    <message>
        <source>State</source>
        <translation>Durum</translation>
    </message>
    <message>
        <source>Evaluation</source>
        <translation>Değerlendirme</translation>
    </message>
    <message>
        <source>Submitted by</source>
        <translation>Gönderen</translation>
    </message>
    <message>
        <source>Reviewed by</source>
        <translation>Gözden geçiren</translation>
    </message>
    <message>
        <source>Note</source>
        <translation>Not</translation>
    </message>
    <message>
        <source>Review note (optional, stays on the team server)</source>
        <translation>Gözden geçirme notu (isteğe bağlı, takım sunucusunda kalır)</translation>
    </message>
    <message>
        <source>Submit to the team</source>
        <translation>Takıma gönder</translation>
    </message>
    <message>
        <source>Reject</source>
        <translation>Reddet</translation>
    </message>
    <message>
        <source>Approve</source>
        <translation>Onayla</translation>
    </message>
    <message>
        <source>Publish this version again</source>
        <translation>Bu versiyonu yeniden yayınla</translation>
    </message>
    <message>
        <source>Published: %1. Your role: %2.</source>
        <translation>Yayında: %1. Rolünüz: %2.</translation>
    </message>
    <message>
        <source>none yet</source>
        <translation>henüz yok</translation>
    </message>
    <message>
        <source>%1 improved, %2 regressed</source>
        <translation>%1 iyileşen, %2 gerileyen</translation>
    </message>
    <message>
        <source>(own version)</source>
        <translation>(kendi versiyonu)</translation>
    </message>
    <message>
        <source>you</source>
        <translation>siz</translation>
    </message>
    <message>
        <source>Only in this project. Submit it so a reviewer can look at it.</source>
        <translation>Yalnızca bu projede. Bir gözden geçirenin bakabilmesi için gönderin.</translation>
    </message>
    <message>
        <source>Waiting for a reviewer.</source>
        <translation>Bir gözden geçireni bekliyor.</translation>
    </message>
    <message>
        <source>Approved; a reviewer can publish it.</source>
        <translation>Onaylandı; bir gözden geçiren yayınlayabilir.</translation>
    </message>
    <message>
        <source>Rejected. Make a new version with the changes.</source>
        <translation>Reddedildi. Değişikliklerle yeni bir versiyon oluşturun.</translation>
    </message>
    <message>
        <source>Published: this is the version the team uses.</source>
        <translation>Yayında: takımın kullandığı versiyon bu.</translation>
    </message>
    <message>
        <source>Published before; it can be published again.</source>
        <translation>Daha önce yayındaydı; yeniden yayınlanabilir.</translation>
    </message>
    <message>
        <source>Taken out of service by a rollback.</source>
        <translation>Geri alma ile yayından kaldırıldı.</translation>
    </message>
    <message>
        <source>Waiting for a reviewer: someone else must approve your version.</source>
        <translation>Gözden geçireni bekliyor: versiyonunuzu başka biri onaylamalı.</translation>
    </message>
</context>
<context>
    <name>QuestionsPage</name>
    <message>
        <source>Questions</source>
        <translation>Sorular</translation>
    </message>
    <message>
        <source>A local model writes question and answer pairs from the documents. Review them: only approved pairs become training data and evaluation questions.</source>
        <translation>Yerel bir model belgelerden soru-cevap çiftleri yazar. Bunları inceleyin: yalnızca onaylanan çiftler eğitim verisi ve değerlendirme sorusu olur.</translation>
    </message>
    <message>
        <source>Add documents first</source>
        <translation>Önce belge ekleyin</translation>
    </message>
    <message>
        <source>Questions are written from the assistant&apos;s documents, in the Documents tab.</source>
        <translation>Sorular, asistanın Belgeler sekmesindeki belgelerinden yazılır.</translation>
    </message>
    <message>
        <source>Write questions</source>
        <translation>Soru yaz</translation>
    </message>
    <message>
        <source>The model runs on this computer and is downloaded once. A larger model writes better questions; on a small GPU a 1.5B model is a good start.</source>
        <translation>Model bu bilgisayarda çalışır ve bir kez indirilir. Daha büyük bir model daha iyi sorular yazar; küçük bir GPU&apos;da 1.5B&apos;lik bir model iyi bir başlangıçtır.</translation>
    </message>
    <message>
        <source>Model</source>
        <translation>Model</translation>
    </message>
    <message>
        <source>Pairs</source>
        <translation>Çift</translation>
    </message>
    <message>
        <source>Cancel</source>
        <translation>İptal</translation>
    </message>
    <message>
        <source>Review</source>
        <translation>İnceleme</translation>
    </message>
    <message>
        <source>Also show what the checks kept out</source>
        <translation>Kontrollerin elediklerini de göster</translation>
    </message>
    <message>
        <source>Status</source>
        <translation>Durum</translation>
    </message>
    <message>
        <source>For</source>
        <translation>Amaç</translation>
    </message>
    <message>
        <source>Question</source>
        <translation>Soru</translation>
    </message>
    <message>
        <source>Answer</source>
        <translation>Cevap</translation>
    </message>
    <message>
        <source>Source</source>
        <translation>Kaynak</translation>
    </message>
    <message>
        <source>Approve</source>
        <translation>Onayla</translation>
    </message>
    <message>
        <source>Reject</source>
        <translation>Reddet</translation>
    </message>
    <message>
        <source>Undo</source>
        <translation>Geri al</translation>
    </message>
    <message>
        <source>Save and approve</source>
        <translation>Kaydet ve onayla</translation>
    </message>
    <message>
        <source>Use approved pairs</source>
        <translation>Onaylananları kullan</translation>
    </message>
    <message>
        <source>Open the dataset</source>
        <translation>Veri setini aç</translation>
    </message>
    <message>
        <source>%1 · %2 · %3 pairs</source>
        <translation>%1 · %2 · %3 çift</translation>
    </message>
    <message>
        <source>Writing questions… %1 of %2 pairs kept, %3 of %4 passages read</source>
        <translation>Sorular yazılıyor… tutulan çift: %1/%2, okunan bölüm: %3/%4</translation>
    </message>
    <message>
        <source>Training</source>
        <translation>Eğitim</translation>
    </message>
    <message>
        <source>Evaluation</source>
        <translation>Değerlendirme</translation>
    </message>
    <message>
        <source>%1, p. %2</source>
        <translation>%1, s. %2</translation>
    </message>
    <message>
        <source>Approved</source>
        <translation>Onaylandı</translation>
    </message>
    <message>
        <source>Rejected</source>
        <translation>Reddedildi</translation>
    </message>
    <message>
        <source>Waiting</source>
        <translation>Bekliyor</translation>
    </message>
    <message>
        <source>Kept out: %1</source>
        <translation>Elendi: %1</translation>
    </message>
    <message>
        <source>too short</source>
        <translation>çok kısa</translation>
    </message>
    <message>
        <source>too long</source>
        <translation>çok uzun</translation>
    </message>
    <message>
        <source>unclear without its passage</source>
        <translation>kendi bölümü olmadan anlaşılmıyor</translation>
    </message>
    <message>
        <source>asks about sources or names</source>
        <translation>kaynak ya da isim soruyor</translation>
    </message>
    <message>
        <source>a number is not in the passage</source>
        <translation>bir sayı bölümde yok</translation>
    </message>
    <message>
        <source>the answer is not in the passage</source>
        <translation>cevap bölümde yok</translation>
    </message>
    <message>
        <source>asked already</source>
        <translation>zaten soruldu</translation>
    </message>
    <message>
        <source>also an evaluation question</source>
        <translation>değerlendirme sorusuyla aynı</translation>
    </message>
    <message>
        <source>%1 approved, %2 rejected, %3 waiting; the checks kept out %4.</source>
        <translation>%1 onaylandı, %2 reddedildi, %3 bekliyor; kontroller %4 çifti eledi.</translation>
    </message>
    <message>
        <source>Approved pairs are saved as a training dataset (%1 pairs) and an eval set (%2 questions), and chosen for the next run.</source>
        <translation>Onaylanan çiftler bir eğitim veri seti (%1 çift) ve bir değerlendirme seti (%2 soru) olarak kaydedilir ve sonraki eğitim için seçilir.</translation>
    </message>
    <message>
        <source>The model wrote: %1 — %2</source>
        <translation>Modelin yazdığı: %1 — %2</translation>
    </message>
    <message>
        <source>Approve pairs first: select them in the list and press Approve.</source>
        <translation>Önce çiftleri onaylayın: listeden seçip Onayla&apos;ya basın.</translation>
    </message>
    <message>
        <source>Saving the approved pairs…</source>
        <translation>Onaylanan çiftler kaydediliyor…</translation>
    </message>
</context>
<context>
    <name>ServerDialog</name>
    <message>
        <source>Connect a server</source>
        <translation>Sunucu bağla</translation>
    </message>
    <message>
        <source>Train on your own computer or server over SSH, for example a GPU machine or an old laptop with Linux. Studio makes its own key and adds the server to your SSH settings. A window opens where you type the server&apos;s password once: Tunehive never sees it.</source>
        <translation>SSH ile kendi bilgisayarınızda veya sunucunuzda eğitin; örneğin GPU&apos;lu bir makinede ya da Linux kurulu eski bir dizüstünde. Studio kendi anahtarını oluşturur ve sunucuyu SSH ayarlarınıza ekler. Açılan pencerede sunucunun şifresini bir kez yazarsınız: Tunehive şifreyi hiç görmez.</translation>
    </message>
    <message>
        <source>User name on the server</source>
        <translation>Sunucudaki kullanıcı adı</translation>
    </message>
    <message>
        <source>Address</source>
        <translation>Adres</translation>
    </message>
    <message>
        <source>User</source>
        <translation>Kullanıcı</translation>
    </message>
    <message>
        <source>Port</source>
        <translation>Port</translation>
    </message>
    <message>
        <source>Name in Studio</source>
        <translation>Studio&apos;daki adı</translation>
    </message>
    <message>
        <source>Cancel</source>
        <translation>İptal</translation>
    </message>
    <message>
        <source>Check again</source>
        <translation>Tekrar kontrol et</translation>
    </message>
    <message>
        <source>Connect</source>
        <translation>Bağlan</translation>
    </message>
    <message>
        <source>Preparing the key…</source>
        <translation>Anahtar hazırlanıyor…</translation>
    </message>
    <message>
        <source>Type the password of %1 on %2 in the window that opened. When it says the key is installed, the window closes and Studio checks the connection.</source>
        <translation>Açılan pencerede %2 üzerindeki %1 kullanıcısının şifresini yazın. Anahtar kurulduğunda pencere kapanır ve Studio bağlantıyı kontrol eder.</translation>
    </message>
    <message>
        <source>Checking…</source>
        <translation>Kontrol ediliyor…</translation>
    </message>
    <message>
        <source>Enter the server&apos;s address, for example 192.168.1.200 or lab-pc.local.</source>
        <translation>Sunucunun adresini yazın, örneğin 192.168.1.200 ya da lab-pc.local.</translation>
    </message>
    <message>
        <source>Enter your user name on the server (the name you log in with there), for example egemen. Letters, digits, dots, dashes and underscores only.</source>
        <translation>Sunucudaki kullanıcı adınızı yazın (orada giriş yaptığınız ad), örneğin egemen. Yalnızca harf, rakam, nokta, tire ve alt çizgi.</translation>
    </message>
    <message>
        <source>The name in Studio can use letters, digits, dots, dashes and underscores, without spaces, for example lab-laptop.</source>
        <translation>Studio&apos;daki ad harf, rakam, nokta, tire ve alt çizgi içerebilir, boşluk içeremez; örneğin lab-laptop.</translation>
    </message>
</context>
<context>
    <name>ServerTab</name>
    <message>
        <source>Check again</source>
        <translation>Yeniden kontrol et</translation>
    </message>
    <message>
        <source>Installing uv, then Tunehive… The server downloads PyTorch and the other dependencies; this can take several minutes.</source>
        <translation>Önce uv, sonra Tunehive kuruluyor… Sunucu PyTorch&apos;u ve diğer bağımlılıkları indiriyor; bu birkaç dakika sürebilir.</translation>
    </message>
    <message>
        <source>Installing Tunehive… The server downloads PyTorch and the other dependencies; this can take several minutes.</source>
        <translation>Tunehive kuruluyor… Sunucu PyTorch&apos;u ve diğer bağımlılıkları indiriyor; bu birkaç dakika sürebilir.</translation>
    </message>
    <message>
        <source>Install uv and Tunehive</source>
        <translation>uv ve Tunehive&apos;ı kur</translation>
    </message>
    <message>
        <source>uv and Tunehive are not installed here. Studio installs uv for your user (from astral.sh, no administrator rights), then the same Tunehive as on this computer.</source>
        <translation>Burada uv ve Tunehive kurulu değil. Studio önce uv&apos;yi kullanıcınız için kurar (astral.sh&apos;tan, yönetici yetkisi gerekmez), sonra bu bilgisayardakiyle aynı Tunehive&apos;ı.</translation>
    </message>
    <message>
        <source>Install Tunehive</source>
        <translation>Tunehive&apos;ı kur</translation>
    </message>
    <message>
        <source>Tunehive is not installed here. Studio installs the same Tunehive as on this computer.</source>
        <translation>Burada Tunehive kurulu değil. Studio bu bilgisayardakiyle aynı Tunehive&apos;ı kurar.</translation>
    </message>
    <message>
        <source>Connecting to %1…</source>
        <translation>%1 sunucusuna bağlanılıyor…</translation>
    </message>
    <message>
        <source>Connected over SSH with Tunehive&apos;s key.</source>
        <translation>Tunehive anahtarıyla SSH üzerinden bağlı.</translation>
    </message>
    <message>
        <source>driver %1</source>
        <translation>sürücü %1</translation>
    </message>
    <message>
        <source>No NVIDIA GPU found: training would run on the CPU (slow).</source>
        <translation>NVIDIA GPU bulunamadı: eğitim CPU üzerinde çalışır (yavaş).</translation>
    </message>
    <message>
        <source>%1 free</source>
        <translation>%1 boş</translation>
    </message>
    <message>
        <source>%1 cores</source>
        <translation>%1 çekirdek</translation>
    </message>
    <message>
        <source>not installed</source>
        <translation>kurulu değil</translation>
    </message>
    <message>
        <source>System</source>
        <translation>Sistem</translation>
    </message>
    <message>
        <source>Kernel</source>
        <translation>Çekirdek sürümü</translation>
    </message>
    <message>
        <source>Processor</source>
        <translation>İşlemci</translation>
    </message>
    <message>
        <source>Memory</source>
        <translation>Bellek</translation>
    </message>
    <message>
        <source>Free disk</source>
        <translation>Boş disk</translation>
    </message>
    <message>
        <source>Running for</source>
        <translation>Açık kalma süresi</translation>
    </message>
</context>
<context>
    <name>Sidebar</name>
    <message>
        <source>WORKFLOW</source>
        <translation>İŞ AKIŞI</translation>
    </message>
    <message>
        <source>Home</source>
        <translation>Ana sayfa</translation>
    </message>
    <message>
        <source>1  Prepare</source>
        <translation>1  Hazırla</translation>
    </message>
    <message>
        <source>2  Results</source>
        <translation>2  Sonuçlar</translation>
    </message>
    <message>
        <source>The latest run, versions and all runs</source>
        <translation>Son eğitim, sürümler ve tüm eğitimler</translation>
    </message>
    <message>
        <source>Dataset, documents, base model and training settings</source>
        <translation>Veri seti, belgeler, temel model ve eğitim ayarları</translation>
    </message>
    <message>
        <source>Training, evaluation, export and publishing</source>
        <translation>Eğitim, değerlendirme, dışa aktarma ve yayınlama</translation>
    </message>
    <message>
        <source>RECENT RUNS</source>
        <translation>SON ÇALIŞMALAR</translation>
    </message>
    <message>
        <source>Compare</source>
        <translation>Karşılaştır</translation>
    </message>
    <message>
        <source>Compare the settings and loss curves of runs</source>
        <translation>Eğitimlerin ayarlarını ve loss eğrilerini karşılaştırın</translation>
    </message>
    <message>
        <source>No runs yet</source>
        <translation>Henüz çalışma yok</translation>
    </message>
    <message>
        <source>loss %1</source>
        <translation>kayıp %1</translation>
    </message>
    <message>
        <source>Open run %1</source>
        <translation>%1 run&apos;ını aç</translation>
    </message>
</context>
<context>
    <name>StudioText</name>
    <message>
        <source>%1 MB</source>
        <translation>%1 MB</translation>
    </message>
    <message>
        <source>%1 KB</source>
        <translation>%1 KB</translation>
    </message>
    <message>
        <source>%1 GB</source>
        <translation>%1 GB</translation>
    </message>
    <message>
        <source>just now</source>
        <translation>az önce</translation>
    </message>
    <message>
        <source>%1 min ago</source>
        <translation>%1 dk önce</translation>
    </message>
    <message>
        <source>%1 h ago</source>
        <translation>%1 sa önce</translation>
    </message>
    <message>
        <source>%1 d ago</source>
        <translation>%1 gün önce</translation>
    </message>
    <message>
        <source>Running</source>
        <translation>Çalışıyor</translation>
    </message>
    <message>
        <source>Finished</source>
        <translation>Tamamlandı</translation>
    </message>
    <message>
        <source>Failed</source>
        <translation>Başarısız</translation>
    </message>
    <message>
        <source>Cancelled</source>
        <translation>İptal edildi</translation>
    </message>
    <message>
        <source>Unknown</source>
        <translation>Bilinmiyor</translation>
    </message>
    <message>
        <source>Not submitted</source>
        <translation>Gönderilmedi</translation>
    </message>
    <message>
        <source>Submitted</source>
        <translation>Gönderildi</translation>
    </message>
    <message>
        <source>Approved</source>
        <translation>Onaylandı</translation>
    </message>
    <message>
        <source>Rejected</source>
        <translation>Reddedildi</translation>
    </message>
    <message>
        <source>Published</source>
        <translation>Yayında</translation>
    </message>
    <message>
        <source>Retired</source>
        <translation>Emekli</translation>
    </message>
    <message>
        <source>Rolled back</source>
        <translation>Geri alındı</translation>
    </message>
    <message>
        <source>admin</source>
        <translation>yönetici</translation>
    </message>
    <message>
        <source>reviewer</source>
        <translation>gözden geçiren</translation>
    </message>
    <message>
        <source>builder</source>
        <translation>geliştirici</translation>
    </message>
    <message>
        <source>member</source>
        <translation>üye</translation>
    </message>
    <message>
        <source>Exact</source>
        <translation>Tam eşleşme</translation>
    </message>
    <message>
        <source>Contains</source>
        <translation>İçerir</translation>
    </message>
    <message>
        <source>Pattern</source>
        <translation>Desen</translation>
    </message>
    <message>
        <source>JSON</source>
        <translation>JSON</translation>
    </message>
    <message>
        <source>ROUGE-L</source>
        <translation>ROUGE-L</translation>
    </message>
    <message>
        <source>Meaning</source>
        <translation>Anlam</translation>
    </message>
    <message>
        <source>Improved</source>
        <translation>İyileşen</translation>
    </message>
    <message>
        <source>Regressed</source>
        <translation>Gerileyen</translation>
    </message>
    <message>
        <source>Unchanged</source>
        <translation>Değişmeyen</translation>
    </message>
    <message>
        <source>%1 h %2 min</source>
        <translation>%1 sa %2 dk</translation>
    </message>
    <message>
        <source>%1 min</source>
        <translation>%1 dk</translation>
    </message>
    <message>
        <source>%1 s</source>
        <translation>%1 sn</translation>
    </message>
    <message>
        <source>Created assistant %1</source>
        <translation>%1 asistanını oluşturdu</translation>
    </message>
    <message>
        <source>Loaded dataset %1 (%2 rows)</source>
        <translation>%1 veri setini yükledi (%2 satır)</translation>
    </message>
    <message>
        <source>unnamed</source>
        <translation>adsız</translation>
    </message>
    <message>
        <source>Started training %1 for %2</source>
        <translation>%2 için %1 eğitimini başlattı</translation>
    </message>
    <message>
        <source>Finished training %1</source>
        <translation>%1 eğitimini tamamladı</translation>
    </message>
    <message>
        <source>Finished training %1 · loss %2</source>
        <translation>%1 eğitimini tamamladı · kayıp %2</translation>
    </message>
    <message>
        <source>Training %1 failed</source>
        <translation>%1 eğitimi başarısız oldu</translation>
    </message>
    <message>
        <source>Cancelled training %1</source>
        <translation>%1 eğitimini iptal etti</translation>
    </message>
    <message>
        <source>Validated %1 · val loss %2</source>
        <translation>%1 doğrulandı · doğrulama kaybı %2</translation>
    </message>
    <message>
        <source>Evaluated %1: %2 improved, %3 regressed</source>
        <translation>%1 değerlendirildi: %2 iyileşen, %3 gerileyen</translation>
    </message>
    <message>
        <source>Created version %1 of %2</source>
        <translation>%2 için %1 sürümünü oluşturdu</translation>
    </message>
    <message>
        <source>Submitted version %1 of %2 for review</source>
        <translation>%2 için %1 versiyonunu gözden geçirmeye gönderdi</translation>
    </message>
    <message>
        <source>Approved their own version %1 of %2</source>
        <translation>%2 için kendi %1 versiyonunu onayladı</translation>
    </message>
    <message>
        <source>Approved version %1 of %2</source>
        <translation>%2 için %1 versiyonunu onayladı</translation>
    </message>
    <message>
        <source>Rejected version %1 of %2</source>
        <translation>%2 için %1 versiyonunu reddetti</translation>
    </message>
    <message>
        <source>Published version %1 of %2</source>
        <translation>%2 için %1 versiyonunu yayınladı</translation>
    </message>
    <message>
        <source>Rolled %2 back from %1 to %3</source>
        <translation>%2 asistanını %1 versiyonundan %3 versiyonuna geri aldı</translation>
    </message>
    <message>
        <source>Found an answer of %1 (%2) helpful</source>
        <translation>%1 (%2) cevabını faydalı buldu</translation>
    </message>
    <message>
        <source>Found an answer of %1 (%2) not helpful</source>
        <translation>%1 (%2) cevabını faydalı bulmadı</translation>
    </message>
    <message>
        <source>Indexed %1 documents (%2 passages) for %3</source>
        <translation>%3 için %1 belgeyi (%2 bölüm) dizinledi</translation>
    </message>
    <message>
        <source>Masked %1 values in a dataset for %2 (%3 rows left out)</source>
        <translation>%2 için bir veri setinde %1 değer maskelendi (%3 satır çıkarıldı)</translation>
    </message>
    <message>
        <source>Wrote %1 questions for %2 (%3 passed the checks)</source>
        <translation>%2 için %1 soru yazdı (%3 tanesi kontrollerden geçti)</translation>
    </message>
    <message>
        <source>Came online</source>
        <translation>Çevrimiçi oldu</translation>
    </message>
    <message>
        <source>Went offline</source>
        <translation>Çevrimdışı oldu</translation>
    </message>
    <message>
        <source>%1B</source>
        <translation>%1B</translation>
    </message>
    <message>
        <source>The dataset file could not be found.</source>
        <translation>Veri seti dosyası bulunamadı.</translation>
    </message>
    <message>
        <source>The dataset file could not be read as UTF-8 text.</source>
        <translation>Veri seti dosyası UTF-8 metin olarak okunamadı.</translation>
    </message>
    <message>
        <source>The dataset has no rows.</source>
        <translation>Veri setinde hiç satır yok.</translation>
    </message>
    <message>
        <source>Line {line} of the dataset is not valid JSON.</source>
        <translation>Veri setinin {line}. satırı geçerli bir JSON değil.</translation>
    </message>
    <message>
        <source>Line {line} of the dataset is not a JSON object.</source>
        <translation>Veri setinin {line}. satırı bir JSON nesnesi değil.</translation>
    </message>
    <message>
        <source>Files ending in &apos;{suffix}&apos; can&apos;t be read. Use JSONL, CSV or Parquet.</source>
        <translation>&apos;{suffix}&apos; uzantılı dosyalar okunamıyor. JSONL, CSV ya da Parquet kullanın.</translation>
    </message>
    <message>
        <source>Line {line} of the CSV file has more cells than the header.</source>
        <translation>CSV dosyasının {line}. satırında başlıktan fazla hücre var.</translation>
    </message>
    <message>
        <source>The Parquet file could not be read.</source>
        <translation>Parquet dosyası okunamadı.</translation>
    </message>
    <message>
        <source>Columns were mapped to Tunehive&apos;s format: {mapping}.</source>
        <translation>Sütunlar Tunehive biçimine eşlendi: {mapping}.</translation>
    </message>
    <message>
        <source>Hugging Face has no dataset &apos;{repo_id}&apos;, or it needs access you don&apos;t have.</source>
        <translation>Hugging Face&apos;te &apos;{repo_id}&apos; adlı bir veri seti yok ya da erişim izniniz yok.</translation>
    </message>
    <message>
        <source>The dataset has no split &apos;{split}&apos;.</source>
        <translation>Veri setinde &apos;{split}&apos; adlı bir bölüm yok.</translation>
    </message>
    <message>
        <source>The dataset could not be downloaded from Hugging Face. Check the connection.</source>
        <translation>Veri seti Hugging Face&apos;ten indirilemedi. Bağlantıyı kontrol edin.</translation>
    </message>
    <message>
        <source>The &apos;{column}&apos; column is missing or empty in {count} rows.</source>
        <translation>&apos;{column}&apos; sütunu {count} satırda eksik ya da boş.</translation>
    </message>
    <message>
        <source>The &apos;{column}&apos; column must be text, but it is not in {count} rows.</source>
        <translation>&apos;{column}&apos; sütunu metin olmalı, ancak {count} satırda değil.</translation>
    </message>
    <message>
        <source>The &apos;messages&apos; column must be a list of messages with a role (system, user or assistant) and text content, but it is not in {count} rows.</source>
        <translation>&apos;messages&apos; sütunu, rolü (system, user ya da assistant) ve metin içeriği olan mesajlardan oluşan bir liste olmalı, ancak {count} satırda değil.</translation>
    </message>
    <message>
        <source>{count} conversations have no assistant reply after a user message.</source>
        <translation>{count} konuşmada kullanıcı mesajından sonra asistan cevabı yok.</translation>
    </message>
    <message>
        <source>This model has no chat template, so it cannot be trained on chat data. Use a chat model or the instruction format.</source>
        <translation>Bu modelin sohbet şablonu yok, bu yüzden sohbet verisiyle eğitilemez. Bir sohbet modeli ya da talimat formatı kullanın.</translation>
    </message>
    <message>
        <source>The dataset has only {count} examples, too few for a validation split. Training without validation.</source>
        <translation>Veri setinde yalnızca {count} örnek var; doğrulama ayırmak için çok az. Eğitim doğrulamasız yapılacak.</translation>
    </message>
    <message>
        <source>Only {count} validation examples (fewer than 50), so validation loss will be noisy.</source>
        <translation>Yalnızca {count} doğrulama örneği var (50&apos;den az), bu yüzden doğrulama kaybı gürültülü olacak.</translation>
    </message>
    <message>
        <source>{count} training examples ask the same question as a validation example and were left out of training.</source>
        <translation>{count} eğitim örneği bir doğrulama örneğiyle aynı soruyu soruyor ve eğitimden çıkarıldı.</translation>
    </message>
    <message>
        <source>{count} rows of the eval set are not valid (first: row {first}). Each row needs a prompt, a check type and what that check needs (a reference, pattern or keywords).</source>
        <translation>Değerlendirme setinin {count} satırı geçerli değil (ilki: {first}. satır). Her satırda bir soru, bir kontrol türü ve o kontrolün gerektirdiği alan (referans, desen ya da anahtar kelimeler) olmalı.</translation>
    </message>
    <message>
        <source>The eval set uses these IDs more than once: {ids}.</source>
        <translation>Değerlendirme setinde şu kimlikler birden fazla kez kullanılmış: {ids}.</translation>
    </message>
    <message>
        <source>Run &apos;{run_id}&apos; has not finished successfully, so it cannot be evaluated.</source>
        <translation>&apos;{run_id}&apos; çalışması başarıyla tamamlanmadığı için değerlendirilemez.</translation>
    </message>
    <message>
        <source>Run &apos;{run_id}&apos; has no evaluation report yet. Run &apos;tunehive evaluate&apos; first.</source>
        <translation>&apos;{run_id}&apos; çalışmasının henüz bir değerlendirme raporu yok. Önce &apos;tunehive evaluate&apos; çalıştırın.</translation>
    </message>
    <message>
        <source>The evaluation of run &apos;{run_id}&apos; was compared with an older version. Evaluate it again before creating a version.</source>
        <translation>&apos;{run_id}&apos; çalışmasının değerlendirmesi daha eski bir sürümle karşılaştırılmış. Sürüm oluşturmadan önce yeniden değerlendirin.</translation>
    </message>
    <message>
        <source>Evaluation failed because of an unexpected error. See the log file for details.</source>
        <translation>Değerlendirme beklenmeyen bir hata nedeniyle başarısız oldu. Ayrıntılar için günlük dosyasına bakın.</translation>
    </message>
    <message>
        <source>The background process stopped unexpectedly.</source>
        <translation>Arka plan işlemi beklenmedik şekilde durdu.</translation>
    </message>
    <message>
        <source>Run &apos;{run_id}&apos; is already version {version_id}.</source>
        <translation>&apos;{run_id}&apos; çalışması zaten {version_id} sürümü.</translation>
    </message>
    <message>
        <source>There is no version &apos;{version_id}&apos; of this assistant.</source>
        <translation>Bu asistanın &apos;{version_id}&apos; adlı bir sürümü yok.</translation>
    </message>
    <message>
        <source>The adapter of version {version_id} has changed since the version was created, so it cannot be exported.</source>
        <translation>{version_id} sürümünün adaptörü, sürüm oluşturulduktan sonra değişmiş; bu yüzden dışa aktarılamaz.</translation>
    </message>
    <message>
        <source>The export folder is not empty. Choose a new or empty folder.</source>
        <translation>Dışa aktarma klasörü boş değil. Yeni ya da boş bir klasör seçin.</translation>
    </message>
    <message>
        <source>The computer ran out of memory while merging the model. Export the adapter instead, or close other programs and try again.</source>
        <translation>Model birleştirilirken bilgisayarın belleği yetmedi. Bunun yerine adaptörü dışa aktarın ya da diğer programları kapatıp yeniden deneyin.</translation>
    </message>
    <message>
        <source>Export failed because of an unexpected error. See the log file for details.</source>
        <translation>Dışa aktarma beklenmeyen bir hata yüzünden başarısız oldu. Ayrıntılar için log dosyasına bakın.</translation>
    </message>
    <message>
        <source>The team server did not accept the token. Ask your Hub admin for a new one.</source>
        <translation>Takım sunucusu token&apos;ı kabul etmedi. Hub yöneticinizden yenisini isteyin.</translation>
    </message>
    <message>
        <source>Only a Hub admin can do this.</source>
        <translation>Bunu yalnızca bir Hub yöneticisi yapabilir.</translation>
    </message>
    <message>
        <source>The team server has no such item.</source>
        <translation>Takım sunucusunda böyle bir kayıt yok.</translation>
    </message>
    <message>
        <source>The team server could not read the request.</source>
        <translation>Takım sunucusu isteği okuyamadı.</translation>
    </message>
    <message>
        <source>The request is too large for the team server.</source>
        <translation>İstek, takım sunucusu için çok büyük.</translation>
    </message>
    <message>
        <source>The team server can&apos;t be reached. Events are kept here and sent later.</source>
        <translation>Takım sunucusuna ulaşılamıyor. Etkinlikler burada tutulur ve sonra gönderilir.</translation>
    </message>
    <message>
        <source>The team server sent an unexpected response.</source>
        <translation>Takım sunucusu beklenmeyen bir cevap gönderdi.</translation>
    </message>
    <message>
        <source>No team server is set up. Connect to one first.</source>
        <translation>Ayarlı bir takım sunucusu yok. Önce bir sunucuya bağlanın.</translation>
    </message>
    <message>
        <source>The team server can&apos;t do that in the job&apos;s current state.</source>
        <translation>Takım sunucusu işin şu anki durumunda bunu yapamaz.</translation>
    </message>
    <message>
        <source>The team server is getting too many requests from you. Try again in a moment.</source>
        <translation>Takım sunucusu sizden çok fazla istek alıyor. Birazdan yeniden deneyin.</translation>
    </message>
    <message>
        <source>Your storage space on the team server is full. Ask your Hub admin for more space.</source>
        <translation>Takım sunucusundaki depolama alanınız doldu. Hub yöneticinizden daha fazla alan isteyin.</translation>
    </message>
    <message>
        <source>The team server&apos;s certificate could not be verified, so nothing was sent. Check the address, or ask your Hub admin for the server&apos;s CA certificate.</source>
        <translation>Takım sunucusunun sertifikası doğrulanamadı, bu yüzden hiçbir şey gönderilmedi. Adresi kontrol edin ya da Hub yöneticinizden sunucunun CA sertifikasını isteyin.</translation>
    </message>
    <message>
        <source>The CA certificate file can&apos;t be used. Choose the PEM file your Hub admin gave you.</source>
        <translation>CA sertifikası dosyası kullanılamıyor. Hub yöneticinizin verdiği PEM dosyasını seçin.</translation>
    </message>
    <message>
        <source>The training server stopped responding, so the run was stopped.</source>
        <translation>Eğitim sunucusu yanıt vermeyi bıraktı, bu yüzden run durduruldu.</translation>
    </message>
    <message>
        <source>Training on a server needs a model from Hugging Face; the server can&apos;t see folders on this computer.</source>
        <translation>Sunucuda eğitim için Hugging Face&apos;ten bir model gerekir; sunucu bu bilgisayardaki klasörleri göremez.</translation>
    </message>
    <message>
        <source>Training on a server can&apos;t use a separate validation file yet. Use the automatic validation split.</source>
        <translation>Sunucuda eğitim henüz ayrı bir doğrulama dosyası kullanamıyor. Otomatik doğrulama bölümünü kullanın.</translation>
    </message>
    <message>
        <source>The dataset file changed or was damaged during the upload.</source>
        <translation>Veri seti dosyası yükleme sırasında değişti ya da bozuldu.</translation>
    </message>
    <message>
        <source>The team server sent a job this training server can&apos;t accept.</source>
        <translation>Takım sunucusu bu eğitim sunucusunun kabul edemeyeceği bir iş gönderdi.</translation>
    </message>
    <message>
        <source>The training result from the server is damaged or incomplete.</source>
        <translation>Sunucudan gelen eğitim sonucu bozuk ya da eksik.</translation>
    </message>
    <message>
        <source>The server has no result for this run yet.</source>
        <translation>Sunucuda bu run için henüz bir sonuç yok.</translation>
    </message>
    <message>
        <source>No training server is connected to the team server.</source>
        <translation>Takım sunucusuna bağlı bir eğitim sunucusu yok.</translation>
    </message>
    <message>
        <source>8-bit optimizers need an NVIDIA GPU. Choose the default optimizer for this computer.</source>
        <translation>8-bit optimizer&apos;lar NVIDIA GPU gerektirir. Bu bilgisayar için varsayılan optimizer&apos;ı seçin.</translation>
    </message>
    <message>
        <source>FlashAttention 2 needs an NVIDIA GPU.</source>
        <translation>FlashAttention 2 NVIDIA GPU gerektirir.</translation>
    </message>
    <message>
        <source>FlashAttention 2 is not installed here. Choose the automatic attention setting, or install the flash-attn package.</source>
        <translation>FlashAttention 2 burada kurulu değil. Otomatik attention ayarını seçin ya da flash-attn paketini kurun.</translation>
    </message>
    <message>
        <source>That server name can&apos;t be used. Use a Host from your SSH config or user@server.</source>
        <translation>Bu sunucu adı kullanılamaz. SSH yapılandırmanızdaki bir Host adını ya da kullanıcı@sunucu biçimini kullanın.</translation>
    </message>
    <message>
        <source>The OpenSSH client (ssh) was not found on this computer. Install it first.</source>
        <translation>Bu bilgisayarda OpenSSH istemcisi (ssh) bulunamadı. Önce onu kurun.</translation>
    </message>
    <message>
        <source>The server name {host} could not be found. Check that it is right.</source>
        <translation>{host} sunucu adı bulunamadı. Doğru yazıldığını kontrol edin.</translation>
    </message>
    <message>
        <source>The server {host} can&apos;t be reached. Check that it is on and on the network.</source>
        <translation>{host} sunucusuna erişilemiyor. Açık ve ağa bağlı olduğunu kontrol edin.</translation>
    </message>
    <message>
        <source>{host} did not accept the login. Tunehive uses your SSH keys and never asks for a password: check that &apos;ssh {host}&apos; works in a terminal without one.</source>
        <translation>{host} girişi kabul etmedi. Tunehive SSH anahtarlarınızı kullanır ve asla parola sormaz: bir terminalde &apos;ssh {host}&apos; komutunun parolasız çalıştığını kontrol edin.</translation>
    </message>
    <message>
        <source>The host key of {host} is not known yet or has changed. Connect once in a terminal with &apos;ssh {host}&apos; and check the key.</source>
        <translation>{host} sunucusunun anahtarı henüz bilinmiyor ya da değişmiş. Bir terminalde &apos;ssh {host}&apos; ile bir kez bağlanıp anahtarı kontrol edin.</translation>
    </message>
    <message>
        <source>{host} did not answer in time.</source>
        <translation>{host} zamanında yanıt vermedi.</translation>
    </message>
    <message>
        <source>A model file was damaged on the way to the server. Send it again.</source>
        <translation>Bir model dosyası sunucuya giderken bozuldu. Tekrar gönderin.</translation>
    </message>
    <message>
        <source>The model did not arrive completely on the server. Send it again.</source>
        <translation>Model sunucuya tam olarak ulaşmadı. Tekrar gönderin.</translation>
    </message>
    <message>
        <source>{host} could not download the model. Check that it can reach Hugging Face, or send the model from this computer.</source>
        <translation>{host} modeli indiremedi. Hugging Face&apos;e erişebildiğini kontrol edin ya da modeli bu bilgisayardan gönderin.</translation>
    </message>
    <message>
        <source>This computer does not have the model either. Download it here first (choose it in the Base model step), or let the server download it.</source>
        <translation>Bu bilgisayarda da model yok. Önce burada indirin (Temel model adımında seçerek) ya da sunucunun indirmesine izin verin.</translation>
    </message>
    <message>
        <source>Tunehive could not make its SSH key. See the log file for details.</source>
        <translation>Tunehive SSH anahtarını oluşturamadı. Ayrıntılar için günlük dosyasına bakın.</translation>
    </message>
    <message>
        <source>Your SSH config already has a server named {host}. Pick another name.</source>
        <translation>SSH ayarlarınızda zaten {host} adında bir sunucu var. Başka bir ad seçin.</translation>
    </message>
    <message>
        <source>No terminal program was found to type the server&apos;s password in. Add the key by hand with ssh-copy-id.</source>
        <translation>Sunucunun şifresini yazmak için bir terminal programı bulunamadı. Anahtarı ssh-copy-id ile elle ekleyin.</translation>
    </message>
    <message>
        <source>Check the server&apos;s details: a name and user made of letters, digits, &apos;.&apos;, &apos;_&apos; or &apos;-&apos;, a host name or IP address, and a port between 1 and 65535.</source>
        <translation>Sunucu bilgilerini kontrol edin: ad ve kullanıcı harf, rakam, &apos;.&apos;, &apos;_&apos; veya &apos;-&apos; içermeli; adres bir sunucu adı ya da IP adresi olmalı; port 1 ile 65535 arasında olmalı.</translation>
    </message>
    <message>
        <source>Tunehive is not installed on {host}. Set it up from Studio or with &apos;tunehive ssh setup {host}&apos;.</source>
        <translation>{host} üzerinde Tunehive kurulu değil. Studio&apos;dan ya da &apos;tunehive ssh setup {host}&apos; ile kurun.</translation>
    </message>
    <message>
        <source>{host} has Tunehive {remote} and this computer has {local}. Update the server from Studio or with &apos;tunehive ssh setup {host}&apos;.</source>
        <translation>{host} üzerinde Tunehive {remote}, bu bilgisayarda {local} var. Sunucuyu Studio&apos;dan ya da &apos;tunehive ssh setup {host}&apos; ile güncelleyin.</translation>
    </message>
    <message>
        <source>{host} has no NVIDIA GPU that Tunehive can use, so QLoRA can&apos;t run there. Choose LoRA or another server.</source>
        <translation>{host} üzerinde Tunehive&apos;ın kullanabileceği bir NVIDIA GPU yok, bu yüzden QLoRA orada çalışamaz. LoRA&apos;yı ya da başka bir sunucuyu seçin.</translation>
    </message>
    <message>
        <source>uv is not installed on {host}. Studio can install it there (from astral.sh, for your user only, no administrator rights) and then Tunehive.</source>
        <translation>{host} üzerinde uv kurulu değil. Studio onu oraya kurabilir (astral.sh&apos;tan, yalnızca sizin kullanıcınız için, yönetici yetkisi gerekmez), ardından Tunehive&apos;ı.</translation>
    </message>
    <message>
        <source>Installing uv on {host} failed. Check that the server can reach the internet, or install uv there yourself (https://docs.astral.sh/uv/).</source>
        <translation>{host} üzerine uv kurulamadı. Sunucunun internete erişebildiğini kontrol edin ya da uv&apos;yi oraya kendiniz kurun (https://docs.astral.sh/uv/).</translation>
    </message>
    <message>
        <source>{host} has neither curl nor wget to download uv. Install one of them there (for example: sudo apt install curl), then try again.</source>
        <translation>{host} üzerinde uv&apos;yi indirmek için curl ya da wget yok. Birini oraya kurun (örneğin: sudo apt install curl), sonra tekrar deneyin.</translation>
    </message>
    <message>
        <source>This Tunehive can&apos;t be copied to a server because it doesn&apos;t run from a source folder with uv. Install the same version on the server yourself.</source>
        <translation>Bu Tunehive, uv ile bir kaynak klasöründen çalışmadığı için sunucuya kopyalanamıyor. Aynı sürümü sunucuya kendiniz kurun.</translation>
    </message>
    <message>
        <source>Tunehive could not be packaged for the server. See the log file.</source>
        <translation>Tunehive sunucu için paketlenemedi. Günlük dosyasına bakın.</translation>
    </message>
    <message>
        <source>Installing Tunehive on {host} failed. See the log file for details.</source>
        <translation>Tunehive {host} üzerine kurulamadı. Ayrıntılar için günlük dosyasına bakın.</translation>
    </message>
    <message>
        <source>Tunehive on {host} reported an error. See the log file for details.</source>
        <translation>{host} üzerindeki Tunehive bir hata bildirdi. Ayrıntılar için günlük dosyasına bakın.</translation>
    </message>
    <message>
        <source>This run&apos;s ID can&apos;t be used on a server. Use letters, digits, &apos;-&apos; and &apos;_&apos; only.</source>
        <translation>Bu çalıştırmanın kimliği sunucuda kullanılamaz. Yalnızca harf, rakam, &apos;-&apos; ve &apos;_&apos; kullanın.</translation>
    </message>
    <message>
        <source>The server could not read the request.</source>
        <translation>Sunucu isteği okuyamadı.</translation>
    </message>
    <message>
        <source>The server already has a run with this ID.</source>
        <translation>Sunucuda bu kimlikle bir çalıştırma zaten var.</translation>
    </message>
    <message>
        <source>The server has no files for this run.</source>
        <translation>Sunucuda bu çalıştırmaya ait dosya yok.</translation>
    </message>
    <message>
        <source>The run is still training on the server.</source>
        <translation>Çalıştırma sunucuda hâlâ eğitiliyor.</translation>
    </message>
    <message>
        <source>The dataset did not arrive on the server. Start the run again.</source>
        <translation>Veri kümesi sunucuya ulaşmadı. Çalıştırmayı yeniden başlatın.</translation>
    </message>
    <message>
        <source>The dataset is too large to send to the server (4 GiB at most).</source>
        <translation>Veri kümesi sunucuya göndermek için çok büyük (en fazla 4 GiB).</translation>
    </message>
    <message>
        <source>The run stopped on the server without a result. The server may have restarted.</source>
        <translation>Çalıştırma sunucuda sonuç vermeden durdu. Sunucu yeniden başlamış olabilir.</translation>
    </message>
    <message>
        <source>Your role on the team server doesn&apos;t allow this.</source>
        <translation>Takım sunucusundaki rolünüz buna izin vermiyor.</translation>
    </message>
    <message>
        <source>The version package is damaged or incomplete.</source>
        <translation>Versiyon paketi bozuk ya da eksik.</translation>
    </message>
    <message>
        <source>The team server already has a different version with this ID for this assistant.</source>
        <translation>Takım sunucusunda bu asistan için aynı ID&apos;li farklı bir versiyon zaten var.</translation>
    </message>
    <message>
        <source>Another project already submitted an assistant with this ID to the team server.</source>
        <translation>Başka bir proje bu ID&apos;li bir asistanı takım sunucusuna zaten gönderdi.</translation>
    </message>
    <message>
        <source>That can&apos;t be done to the version in its current state.</source>
        <translation>Versiyonun şu anki durumunda bu yapılamaz.</translation>
    </message>
    <message>
        <source>Someone else must approve a version you submitted.</source>
        <translation>Gönderdiğiniz bir versiyonu başka biri onaylamalı.</translation>
    </message>
    <message>
        <source>No version of this assistant is published yet.</source>
        <translation>Bu asistanın henüz yayında bir versiyonu yok.</translation>
    </message>
    <message>
        <source>This version hasn&apos;t been submitted to the team server.</source>
        <translation>Bu versiyon takım sunucusuna gönderilmedi.</translation>
    </message>
    <message>
        <source>This team server doesn&apos;t answer with assistants. An admin can turn it on.</source>
        <translation>Bu takım sunucusu asistanlarla cevap vermiyor. Bir yönetici açabilir.</translation>
    </message>
    <message>
        <source>The assistant is answering other questions. Try again in a moment.</source>
        <translation>Asistan şu anda başka soruları cevaplıyor. Biraz sonra tekrar deneyin.</translation>
    </message>
    <message>
        <source>The assistant could not be started, or it stopped answering. Try again; an admin can check the Hub&apos;s serving log.</source>
        <translation>Asistan başlatılamadı ya da cevap vermeyi bıraktı. Tekrar deneyin; bir yönetici Hub&apos;ın sunum günlüğüne bakabilir.</translation>
    </message>
    <message>
        <source>Streamed answers are not supported yet.</source>
        <translation>Akış halinde cevaplar henüz desteklenmiyor.</translation>
    </message>
    <message>
        <source>Files ending in &apos;{suffix}&apos; can&apos;t be added. Use PDF, Word (.docx), a text file (.txt, .md) or a log (.log, .out, .jsonl).</source>
        <translation>&apos;{suffix}&apos; ile biten dosyalar eklenemez. PDF, Word (.docx), bir metin dosyası (.txt, .md) ya da bir log (.log, .out, .jsonl) kullanın.</translation>
    </message>
    <message>
        <source>The document &apos;{name}&apos; could not be found.</source>
        <translation>&apos;{name}&apos; belgesi bulunamadı.</translation>
    </message>
    <message>
        <source>The document &apos;{name}&apos; is larger than 200 MB.</source>
        <translation>&apos;{name}&apos; belgesi 200 MB&apos;tan büyük.</translation>
    </message>
    <message>
        <source>The log &apos;{name}&apos; is larger than {limit} MB. Add the part you need (for example one day), or split it into smaller files.</source>
        <translation>&apos;{name}&apos; logu {limit} MB&apos;tan büyük. Gereken kısmını (örneğin bir günü) ekleyin ya da daha küçük dosyalara bölün.</translation>
    </message>
    <message>
        <source>The document &apos;{name}&apos; could not be read.</source>
        <translation>&apos;{name}&apos; belgesi okunamadı.</translation>
    </message>
    <message>
        <source>The PDF &apos;{name}&apos; is password-protected. Remove the password first.</source>
        <translation>&apos;{name}&apos; PDF&apos;i parola korumalı. Önce parolayı kaldırın.</translation>
    </message>
    <message>
        <source>No text could be found in the PDF &apos;{name}&apos;. If it is scanned, the scan may be too faint or blurry to read.</source>
        <translation>&apos;{name}&apos; PDF&apos;inde metin bulunamadı. Taranmış bir belgeyse tarama okunamayacak kadar soluk ya da bulanık olabilir.</translation>
    </message>
    <message>
        <source>The PDF &apos;{name}&apos; has scanned pages. Reading them needs the free Tesseract OCR program with Turkish language data, which Tunehive does not download itself. On Windows, install Tesseract from the UB Mannheim installer and tick Turkish under the additional languages; on Linux, install the &apos;tesseract-ocr&apos; and &apos;tesseract-ocr-tur&apos; packages. Then add the document again. If Tesseract is installed somewhere else, set TUNEHIVE_TESSERACT to its path.</source>
        <translation>&apos;{name}&apos; PDF&apos;inde taranmış sayfalar var. Bunları okumak için ücretsiz Tesseract OCR programı ve Türkçe dil verisi gerekir; Tunehive bunları kendisi indirmez. Windows&apos;ta Tesseract&apos;ı UB Mannheim yükleyicisiyle kurun ve ek diller arasında Türkçe&apos;yi işaretleyin; Linux&apos;ta &apos;tesseract-ocr&apos; ve &apos;tesseract-ocr-tur&apos; paketlerini kurun. Ardından belgeyi yeniden ekleyin. Tesseract başka bir yerde kuruluysa TUNEHIVE_TESSERACT değişkenine yolunu yazın.</translation>
    </message>
    <message>
        <source>TUNEHIVE_TESSERACT is set to &apos;{path}&apos;, but the Tesseract program is not there.</source>
        <translation>TUNEHIVE_TESSERACT &apos;{path}&apos; olarak ayarlı, ancak Tesseract programı orada değil.</translation>
    </message>
    <message>
        <source>The Tesseract program at &apos;{path}&apos; does not start. Reinstall it, then try again.</source>
        <translation>&apos;{path}&apos; konumundaki Tesseract programı başlamıyor. Yeniden kurup tekrar deneyin.</translation>
    </message>
    <message>
        <source>Tesseract is installed, but its language data for {languages} is missing. Add it (on Windows, run the Tesseract installer again and tick the language; on Linux, install the &apos;tesseract-ocr-&lt;language&gt;&apos; package), then try again.</source>
        <translation>Tesseract kurulu, ancak {languages} dil verisi eksik. Ekleyip tekrar deneyin (Windows&apos;ta Tesseract yükleyicisini yeniden çalıştırıp dili işaretleyin; Linux&apos;ta &apos;tesseract-ocr-&lt;dil&gt;&apos; paketini kurun).</translation>
    </message>
    <message>
        <source>TUNEHIVE_OCR_LANGUAGES must be Tesseract language codes joined with &apos;+&apos;, like &apos;tur+eng&apos;, not &apos;{languages}&apos;.</source>
        <translation>TUNEHIVE_OCR_LANGUAGES, &apos;+&apos; ile birleştirilmiş Tesseract dil kodları olmalı (&apos;tur+eng&apos; gibi); &apos;{languages}&apos; geçerli değil.</translation>
    </message>
    <message>
        <source>Tesseract could not read page {page} of &apos;{name}&apos;. See the log file for details.</source>
        <translation>Tesseract, &apos;{name}&apos; belgesinin {page}. sayfasını okuyamadı. Ayrıntılar için günlük dosyasına bakın.</translation>
    </message>
    <message>
        <source>The document &apos;{name}&apos; has no text.</source>
        <translation>&apos;{name}&apos; belgesinde metin yok.</translation>
    </message>
    <message>
        <source>There is no document &apos;{name}&apos; in this assistant&apos;s knowledge.</source>
        <translation>Bu asistanın bilgisinde &apos;{name}&apos; adlı bir belge yok.</translation>
    </message>
    <message>
        <source>This installation doesn&apos;t record which version it is. Install it once more with scripts/install-studio.ps1; from then on Studio can update itself.</source>
        <translation>Bu kurulum hangi sürüm olduğunu kaydetmiyor. scripts/install-studio.ps1 ile bir kez daha kurun; bundan sonra Studio kendini güncelleyebilir.</translation>
    </message>
    <message>
        <source>The folder Studio was installed from is gone: {path}</source>
        <translation>Studio&apos;nun kurulduğu klasör artık yok: {path}</translation>
    </message>
    <message>
        <source>Git is needed to check for updates.</source>
        <translation>Güncellemeleri denetlemek için Git gerekiyor.</translation>
    </message>
    <message>
        <source>Could not reach GitHub to check for updates. Try again later.</source>
        <translation>Güncellemeleri denetlemek için GitHub&apos;a ulaşılamadı. Daha sonra yeniden deneyin.</translation>
    </message>
    <message>
        <source>Git could not compare the versions in the folder Studio came from.</source>
        <translation>Git, Studio&apos;nun kurulduğu klasörde sürümleri karşılaştıramadı.</translation>
    </message>
    <message>
        <source>Studio updates itself only on Windows for now.</source>
        <translation>Studio şimdilik yalnızca Windows&apos;ta kendini güncelleyebiliyor.</translation>
    </message>
    <message>
        <source>Add documents to the assistant&apos;s knowledge first.</source>
        <translation>Önce asistanın bilgisine belge ekleyin.</translation>
    </message>
    <message>
        <source>The documents are not indexed yet. Index them first.</source>
        <translation>Belgeler henüz dizinlenmedi. Önce dizinleyin.</translation>
    </message>
    <message>
        <source>The masking profile leaves out every passage, so there is nothing to index. Mask those values instead of leaving out the passages.</source>
        <translation>Maskeleme profili bütün bölümleri dışarıda bırakıyor, bu yüzden dizinlenecek bir şey kalmadı. Bölümleri çıkarmak yerine bu değerleri maskeleyin.</translation>
    </message>
    <message>
        <source>The search index is damaged. Index the documents again.</source>
        <translation>Arama dizini bozuk. Belgeleri yeniden dizinleyin.</translation>
    </message>
    <message>
        <source>The documents have no passage of at least {min_chars} characters to write questions about.</source>
        <translation>Belgelerde soru yazılabilecek en az {min_chars} karakterlik bir bölüm yok.</translation>
    </message>
    <message>
        <source>Writing questions failed because of an unexpected error. See the log file for details.</source>
        <translation>Sorular yazılırken beklenmeyen bir hata oluştu. Ayrıntılar için günlük dosyasına bakın.</translation>
    </message>
    <message>
        <source>There are no generated questions &apos;{generation_id}&apos; for this assistant.</source>
        <translation>Bu asistan için &apos;{generation_id}&apos; adlı üretilmiş soru yok.</translation>
    </message>
    <message>
        <source>Write both a question and an answer.</source>
        <translation>Hem soruyu hem cevabı yazın.</translation>
    </message>
    <message>
        <source>Approve some questions first: only approved ones are saved.</source>
        <translation>Önce bazı soruları onaylayın: yalnızca onaylananlar kaydedilir.</translation>
    </message>
    <message>
        <source>There is no labeling &apos;{labeling_id}&apos; in this project.</source>
        <translation>Bu projede &apos;{labeling_id}&apos; adlı bir etiketleme yok.</translation>
    </message>
    <message>
        <source>Choose the column that holds the texts to label.</source>
        <translation>Etiketlenecek metinlerin bulunduğu sütunu seçin.</translation>
    </message>
    <message>
        <source>The column &apos;{column}&apos; has no text to label.</source>
        <translation>&apos;{column}&apos; sütununda etiketlenecek metin yok.</translation>
    </message>
    <message>
        <source>There is no label &apos;{label}&apos; in this label set.</source>
        <translation>Bu etiket setinde &apos;{label}&apos; adlı bir etiket yok.</translation>
    </message>
    <message>
        <source>There is already a label &apos;{label}&apos;.</source>
        <translation>&apos;{label}&apos; adlı bir etiket zaten var.</translation>
    </message>
    <message>
        <source>Write a name for the label.</source>
        <translation>Etiket için bir ad yazın.</translation>
    </message>
    <message>
        <source>A label can be at most {limit} characters long.</source>
        <translation>Bir etiket en fazla {limit} karakter olabilir.</translation>
    </message>
    <message>
        <source>A label set can have at most {limit} labels.</source>
        <translation>Bir etiket setinde en fazla {limit} etiket olabilir.</translation>
    </message>
    <message>
        <source>Label some texts first: only labeled texts are saved.</source>
        <translation>Önce bazı metinleri etiketleyin: yalnızca etiketli metinler kaydedilir.</translation>
    </message>
    <message>
        <source>All labeled texts were held out for evaluation. Label more texts first.</source>
        <translation>Etiketli metinlerin hepsi değerlendirmeye ayrıldı. Önce daha fazla metin etiketleyin.</translation>
    </message>
    <message>
        <source>&apos;{name}&apos; can&apos;t be the name of a detector: use small letters, digits and _, starting with a letter, and not a built-in name.</source>
        <translation>&apos;{name}&apos; bir algılayıcının adı olamaz: harfle başlayan, küçük harf, rakam ve _ kullanın; yerleşik bir ad da olmasın.</translation>
    </message>
    <message>
        <source>Give the detector &apos;{name}&apos; either a pattern or a word list.</source>
        <translation>&apos;{name}&apos; algılayıcısına ya bir kalıp ya da bir kelime listesi verin.</translation>
    </message>
    <message>
        <source>The pattern of &apos;{name}&apos; is not a valid regular expression.</source>
        <translation>&apos;{name}&apos; kalıbı geçerli bir düzenli ifade değil.</translation>
    </message>
    <message>
        <source>There is no detector &apos;{name}&apos;.</source>
        <translation>&apos;{name}&apos; adında bir algılayıcı yok.</translation>
    </message>
    <message>
        <source>&apos;{tag}&apos; can&apos;t be a tag: use letters, digits, _ and -, at most 30.</source>
        <translation>&apos;{tag}&apos; etiket olamaz: en fazla 30 harf, rakam, _ ve - kullanın.</translation>
    </message>
    <message>
        <source>There is no masking profile &apos;{name}&apos;.</source>
        <translation>&apos;{name}&apos; adında bir maskeleme profili yok.</translation>
    </message>
    <message>
        <source>There is no task template &apos;{template_id}&apos;.</source>
        <translation>&apos;{template_id}&apos; adlı bir görev şablonu yok.</translation>
    </message>
    <message>
        <source>This assistant uses version {version} of the task template &apos;{template_id}&apos;, which this Tunehive doesn&apos;t have. Update Tunehive.</source>
        <translation>Bu asistan &apos;{template_id}&apos; görev şablonunun {version}. sürümünü kullanıyor; bu Tunehive&apos;da o sürüm yok. Tunehive&apos;ı güncelleyin.</translation>
    </message>
    <message>
        <source>Save the fixed dataset as a new file; the original stays unchanged so earlier runs can still be traced to it.</source>
        <translation>Düzeltilmiş veri setini yeni bir dosya olarak kaydedin; orijinal değişmeden kalır, böylece önceki run&apos;lar hâlâ ona bağlanabilir.</translation>
    </message>
    <message>
        <source>The assistant&apos;s documents changed since they were indexed. Index them again first.</source>
        <translation>Asistanın belgeleri dizinlendikten sonra değişti. Önce yeniden dizinleyin.</translation>
    </message>
    <message>
        <source>The assistant&apos;s documents changed after the evaluation. Evaluate again so the version is tested with the documents it will use.</source>
        <translation>Asistanın belgeleri değerlendirmeden sonra değişti. Sürümün kullanacağı belgelerle sınanması için yeniden değerlendirin.</translation>
    </message>
    <message>
        <source>Version {version_id} answers from the assistant&apos;s documents with the base model; it has no trained adapter.</source>
        <translation>{version_id} sürümü asistanın belgelerinden temel modelle cevap verir; eğitilmiş bir adaptörü yoktur.</translation>
    </message>
    <message>
        <source>Evaluate the base model with the assistant&apos;s documents before creating a documents-only version.</source>
        <translation>Yalnızca belgelerle bir sürüm oluşturmadan önce temel modeli asistanın belgeleriyle değerlendirin.</translation>
    </message>
    <message>
        <source>This evaluation is already version {version_id}. Evaluate again to make a new version.</source>
        <translation>Bu değerlendirme zaten {version_id} sürümü. Yeni bir sürüm için yeniden değerlendirin.</translation>
    </message>
    <message>
        <source>This model has no chat template. Answering from documents without training needs a chat (instruct) model.</source>
        <translation>Bu modelin sohbet şablonu yok. Eğitim olmadan belgelerden cevap vermek için bir sohbet (instruct) modeli gerekir.</translation>
    </message>
    <message>
        <source>The base model could not be found.</source>
        <translation>Temel model bulunamadı.</translation>
    </message>
    <message>
        <source>This model has no safetensors weights. Tunehive does not load pickle-based weight files, because they can run code.</source>
        <translation>Bu modelin safetensors ağırlıkları yok. Tunehive, kod çalıştırabildikleri için pickle tabanlı ağırlık dosyalarını yüklemez.</translation>
    </message>
    <message>
        <source>The size of this model could not be read, so its memory use cannot be estimated.</source>
        <translation>Bu modelin boyutu okunamadı, bu yüzden bellek kullanımı tahmin edilemiyor.</translation>
    </message>
    <message>
        <source>No Tunehive project found here. Run &apos;tunehive init&apos; first.</source>
        <translation>Burada bir Tunehive projesi bulunamadı. Önce &apos;tunehive init&apos; çalıştırın.</translation>
    </message>
    <message>
        <source>There is already a Tunehive project in this folder.</source>
        <translation>Bu klasörde zaten bir Tunehive projesi var.</translation>
    </message>
    <message>
        <source>There is no assistant &apos;{assistant_id}&apos; in this project.</source>
        <translation>Bu projede &apos;{assistant_id}&apos; adlı bir asistan yok.</translation>
    </message>
    <message>
        <source>An assistant with the ID &apos;{assistant_id}&apos; already exists.</source>
        <translation>&apos;{assistant_id}&apos; kimlikli bir asistan zaten var.</translation>
    </message>
    <message>
        <source>&apos;{field}&apos; is set by the project. Remove it from the recipe.</source>
        <translation>&apos;{field}&apos; alanını proje belirler. Tariften çıkarın.</translation>
    </message>
    <message>
        <source>The recipe is for a different assistant than &apos;{assistant_id}&apos;. Remove its &apos;assistant_id&apos; or use the matching assistant.</source>
        <translation>Bu tarif &apos;{assistant_id}&apos; dışında bir asistan için. &apos;assistant_id&apos; alanını çıkarın ya da eşleşen asistanı kullanın.</translation>
    </message>
    <message>
        <source>A run with the ID &apos;{run_id}&apos; already exists.</source>
        <translation>&apos;{run_id}&apos; kimlikli bir çalışma zaten var.</translation>
    </message>
    <message>
        <source>QLoRA needs an NVIDIA GPU with CUDA.</source>
        <translation>QLoRA, CUDA destekli bir NVIDIA GPU gerektirir.</translation>
    </message>
    <message>
        <source>The selected device &apos;{device}&apos; is not available.</source>
        <translation>Seçilen &apos;{device}&apos; cihazı kullanılamıyor.</translation>
    </message>
    <message>
        <source>The device ran out of memory. Try a smaller batch size, a shorter maximum length or QLoRA.</source>
        <translation>Cihazın belleği yetmedi. Daha küçük bir batch boyutu, daha kısa bir maksimum uzunluk ya da QLoRA deneyin.</translation>
    </message>
    <message>
        <source>The training process stopped unexpectedly.</source>
        <translation>Eğitim işlemi beklenmedik şekilde durdu.</translation>
    </message>
    <message>
        <source>Training failed because of an unexpected error. See the log file for details.</source>
        <translation>Eğitim beklenmeyen bir hata nedeniyle başarısız oldu. Ayrıntılar için günlük dosyasına bakın.</translation>
    </message>
    <message>
        <source>Only {rows} training examples, each seen {epochs} times: the model will likely learn them by heart instead of the task. Try about 3 epochs, or add more examples.</source>
        <translation>Yalnızca {rows} eğitim örneği var ve her biri {epochs} kez görülecek: model büyük olasılıkla görevi değil örnekleri ezberler. 3 civarı epoch deneyin ya da daha fazla örnek ekleyin.</translation>
    </message>
    <message>
        <source>A LoRA rank of {rank} gives the adapter room to memorize {rows} training examples. A rank of 8 to 16 is enough for this much data.</source>
        <translation>{rank} LoRA rank&apos;ı, adaptöre {rows} eğitim örneğini ezberleyecek kadar yer bırakır. Bu kadar veri için 8 ile 16 arası bir rank yeterli.</translation>
    </message>
    <message>
        <source>A learning rate of {learning_rate} is high for LoRA: the loss may jump or diverge. {suggested} is a common choice.</source>
        <translation>{learning_rate} öğrenme oranı LoRA için yüksek: loss sıçrayabilir ya da ıraksayabilir. Yaygın seçim {suggested}.</translation>
    </message>
    <message>
        <source>A learning rate of {learning_rate} is very low for LoRA: the model will barely change. {suggested} is a common choice.</source>
        <translation>{learning_rate} öğrenme oranı LoRA için çok düşük: model neredeyse hiç değişmez. Yaygın seçim {suggested}.</translation>
    </message>
    <message>
        <source>The memory estimate is {percent}% of what the GPU can use, so training may run out of memory. QLoRA, a smaller batch or a shorter max length lowers it.</source>
        <translation>Bellek tahmini GPU&apos;nun kullanılabilir belleğinin %{percent} kadarı, bu yüzden eğitimde bellek yetmeyebilir. QLoRA, daha küçük bir batch ya da daha kısa bir maksimum uzunluk bunu düşürür.</translation>
    </message>
    <message>
        <source>The memory estimate is {percent}% of what the GPU can use: training will likely run out of memory. Use QLoRA, a smaller batch or a shorter max length.</source>
        <translation>Bellek tahmini GPU&apos;nun kullanılabilir belleğinin %{percent} kadarı: eğitimde büyük olasılıkla bellek yetmez. QLoRA, daha küçük bir batch ya da daha kısa bir maksimum uzunluk kullanın.</translation>
    </message>
    <message>
        <source>Validation loss has risen for {passes} validation passes ({rise}% above its lowest) while training loss kept falling: the model is memorizing the training data. It was best at about {epochs} epochs; train that long next time, or turn on early stopping.</source>
        <translation>Eğitim loss&apos;u düşmeye devam ederken doğrulama loss&apos;u {passes} doğrulama turudur yükseliyor (en düşük değerinin %{rise} üstünde): model eğitim verisini ezberliyor. En iyi hâli yaklaşık {epochs} epoch&apos;taydı; bir dahaki sefere o kadar eğitin ya da erken durdurmayı açın.</translation>
    </message>
    <message>
        <source>Validation loss has risen for {passes} validation passes ({rise}% above its lowest) while training loss kept falling: the model is memorizing the training data. Train for fewer steps next time, or turn on early stopping.</source>
        <translation>Eğitim loss&apos;u düşmeye devam ederken doğrulama loss&apos;u {passes} doğrulama turudur yükseliyor (en düşük değerinin %{rise} üstünde): model eğitim verisini ezberliyor. Bir dahaki sefere daha az adım eğitin ya da erken durdurmayı açın.</translation>
    </message>
    <message>
        <source>{count} of {total} rows ({percent}%) repeat other rows and are skipped, so only {left} examples are left. Check how the file was exported or merged.</source>
        <translation>{total} satırın {count} tanesi (%{percent}) başka satırların tekrarı ve atlanıyor; geriye yalnızca {left} örnek kalıyor. Dosyanın nasıl dışa aktarıldığını ya da birleştirildiğini kontrol edin.</translation>
    </message>
    <message>
        <source>The checks kept out {percent}% of what {model} wrote (answers not in the passage, questions that need it, unreadable replies). A larger model usually writes better pairs, if the GPU has room for it.</source>
        <translation>Kontroller {model} modelinin yazdıklarının %{percent} kadarını dışarıda bıraktı (pasajda olmayan cevaplar, pasaj olmadan anlaşılmayan sorular, okunamayan yanıtlar). GPU&apos;da yer varsa daha büyük bir model genellikle daha iyi çiftler yazar.</translation>
    </message>
    <message>
        <source>{count} values in {rows} of the first {checked} rows look like personal data (e-mail addresses, phone numbers, ID numbers and the like). A model can learn and repeat them: check the dataset with Personal data… and mask what it should not learn.</source>
        <translation>İlk {checked} satırın {rows} tanesinde {count} değer kişisel veriye benziyor (e-posta adresleri, telefon numaraları, kimlik numaraları gibi). Model bunları öğrenip tekrarlayabilir: veri setini Kişisel veri… ile kontrol edin ve öğrenmemesi gerekenleri maskeleyin.</translation>
    </message>
    <message>
        <source>With {count} questions, each one is worth {points}% of the pass rate, so small differences between runs may be chance. 50 or more questions compare more reliably.</source>
        <translation>{count} soruyla her soru başarı oranını %{points} kadar değiştirir, bu yüzden eğitimler arasındaki küçük farklar tesadüf olabilir. 50 ya da daha fazla soru daha güvenilir bir karşılaştırma sağlar.</translation>
    </message>
    <message>
        <source>The assistant has no documents and no training data yet.</source>
        <translation>Asistanın henüz belgesi de eğitim verisi de yok.</translation>
    </message>
    <message>
        <source>The assistant has {documents} documents ({pages} pages, {passages} passages) it can answer from without any training.</source>
        <translation>Asistanın hiç eğitim olmadan cevap verebileceği {documents} belgesi var ({pages} sayfa, {passages} parça).</translation>
    </message>
    <message>
        <source>With the documents, the base model answered {improved} questions better and {regressed} worse than without them.</source>
        <translation>Temel model belgelerle, belgesiz haline göre {improved} soruyu daha iyi, {regressed} soruyu daha kötü cevapladı.</translation>
    </message>
    <message>
        <source>The documents did not make the base model&apos;s answers better: {improved} questions improved and {regressed} got worse.</source>
        <translation>Belgeler temel modelin cevaplarını iyileştirmedi: {improved} soru iyileşti, {regressed} soru kötüleşti.</translation>
    </message>
    <message>
        <source>The documents changed after the documents-only evaluation, so its results may no longer hold.</source>
        <translation>Belgeler, yalnızca belgelerle yapılan değerlendirmeden sonra değişti; sonuçları artık geçerli olmayabilir.</translation>
    </message>
    <message>
        <source>The answers need exact facts from the documents. Answering from the documents keeps them exact and up to date without training.</source>
        <translation>Cevaplarda belgelerdeki kesin bilgiler gerekiyor. Belgelerden cevap vermek, eğitim olmadan bu bilgileri doğru ve güncel tutar.</translation>
    </message>
    <message>
        <source>The answers need a style, format or behavior. Fine-tuning teaches that; documents alone don&apos;t.</source>
        <translation>Cevaplarda bir üslup, biçim ya da davranış gerekiyor. Bunu ince ayar öğretir; belgeler tek başına öğretmez.</translation>
    </message>
    <message>
        <source>{share}% of the test questions check a format (JSON or a pattern), which fine-tuning teaches better than documents.</source>
        <translation>Test sorularının %{share} kadarı bir biçimi (JSON ya da bir kalıp) denetliyor; biçimi ince ayar belgelerden daha iyi öğretir.</translation>
    </message>
    <message>
        <source>There are {rows} training examples, enough to fine-tune.</source>
        <translation>{rows} eğitim örneği var; ince ayar için yeterli.</translation>
    </message>
    <message>
        <source>There are only {rows} training examples; fine-tuning needs at least {minimum}.</source>
        <translation>Yalnızca {rows} eğitim örneği var; ince ayar için en az {minimum} gerekir.</translation>
    </message>
    <message>
        <source>Fine-tuning helped: the newest evaluated run answered {improved} questions better and {regressed} worse.</source>
        <translation>İnce ayar işe yaradı: değerlendirilen en yeni çalışma {improved} soruyu daha iyi, {regressed} soruyu daha kötü cevapladı.</translation>
    </message>
    <message>
        <source>Fine-tuning has not helped yet: the newest evaluated run answered {improved} questions better and {regressed} worse.</source>
        <translation>İnce ayar henüz işe yaramadı: değerlendirilen en yeni çalışma {improved} soruyu daha iyi, {regressed} soruyu daha kötü cevapladı.</translation>
    </message>
    <message>
        <source>Pass rate with the documents only: {documents}%. Pass rate of the newest fine-tuned run: {trained}%.</source>
        <translation>Yalnızca belgelerle geçme oranı: %{documents}. İnce ayarlı en yeni çalışmanın geçme oranı: %{trained}.</translation>
    </message>
    <message>
        <source>Answering from documents needs no training, so try it first. Fine-tune later if the evaluation shows gaps in style or format.</source>
        <translation>Belgelerden cevap vermek eğitim gerektirmez; önce bunu deneyin. Değerlendirme üslupta ya da biçimde eksik gösterirse sonra ince ayar yapın.</translation>
    </message>
    <message>
        <source>{train} approved question pairs can be used for training and {eval} for testing.</source>
        <translation>Onaylanan soru-cevap çiftlerinden {train} tanesi eğitimde, {eval} tanesi testte kullanılabilir.</translation>
    </message>
    <message>
        <source>{count} generated question pairs are waiting for review.</source>
        <translation>Yazılan {count} soru-cevap çifti incelenmeyi bekliyor.</translation>
    </message>
    <message>
        <source>Add the documents the assistant should answer from.</source>
        <translation>Asistanın cevap vereceği belgeleri ekleyin.</translation>
    </message>
    <message>
        <source>Add a dataset with examples of the answers you want.</source>
        <translation>İstediğiniz cevaplardan örnekler içeren bir veri seti ekleyin.</translation>
    </message>
    <message>
        <source>Build the search index of the documents.</source>
        <translation>Belgelerin arama dizinini oluşturun.</translation>
    </message>
    <message>
        <source>Check the documents: they may not hold the answers to the test questions.</source>
        <translation>Belgeleri kontrol edin: test sorularının cevapları belgelerde olmayabilir.</translation>
    </message>
    <message>
        <source>Review the generated question pairs and approve the good ones.</source>
        <translation>Yazılan soru-cevap çiftlerini inceleyin ve iyi olanları onaylayın.</translation>
    </message>
    <message>
        <source>Write question pairs from the documents and approve them, or add a dataset.</source>
        <translation>Belgelerden soru-cevap çiftleri yazdırıp onaylayın ya da bir veri seti ekleyin.</translation>
    </message>
    <message>
        <source>Evaluate the base model with the documents to see how well it answers.</source>
        <translation>Ne kadar iyi cevap verdiğini görmek için temel modeli belgelerle değerlendirin.</translation>
    </message>
    <message>
        <source>Turn the documents-only evaluation into a version.</source>
        <translation>Yalnızca belgelerle yapılan değerlendirmeyi bir versiyona dönüştürün.</translation>
    </message>
    <message>
        <source>Submit the newest version for publishing.</source>
        <translation>En yeni versiyonu yayına gönderin.</translation>
    </message>
    <message>
        <source>Choose a dataset for training: your own file or the approved question pairs.</source>
        <translation>Eğitim için bir veri seti seçin: kendi dosyanız ya da onaylanan soru-cevap çiftleri.</translation>
    </message>
    <message>
        <source>Pick a base model and start a training run.</source>
        <translation>Bir temel model seçin ve bir eğitim çalışması başlatın.</translation>
    </message>
    <message>
        <source>Evaluate the newest finished run to see if fine-tuning helps.</source>
        <translation>İnce ayarın işe yarayıp yaramadığını görmek için biten en yeni çalışmayı değerlendirin.</translation>
    </message>
    <message>
        <source>Turn the evaluated run into a version.</source>
        <translation>Değerlendirilen çalışmayı bir versiyona dönüştürün.</translation>
    </message>
    <message>
        <source>Improve the training data: more or better examples of the answers you want.</source>
        <translation>Eğitim verisini iyileştirin: istediğiniz cevaplardan daha çok ya da daha iyi örnek.</translation>
    </message>
    <message>
        <source>Fast</source>
        <translation>Hızlı</translation>
    </message>
    <message>
        <source>Balanced</source>
        <translation>Dengeli</translation>
    </message>
    <message>
        <source>Best quality</source>
        <translation>En iyi kalite</translation>
    </message>
    <message>
        <source>Suggested base models: %1 to %2 parameters; preset: %3.</source>
        <translation>Önerilen temel modeller: %1 ile %2 parametre arası; ön ayar: %3.</translation>
    </message>
</context>
<context>
    <name>SystemInfoDialog</name>
    <message>
        <source>System info</source>
        <translation>Sistem bilgileri</translation>
    </message>
    <message>
        <source>This computer</source>
        <translation>Bu bilgisayar</translation>
    </message>
    <message>
        <source>Connect a server…</source>
        <translation>Sunucu bağla…</translation>
    </message>
    <message>
        <source>Close</source>
        <translation>Kapat</translation>
    </message>
</context>
<context>
    <name>TaskTemplate</name>
    <message>
        <source>Course assistant</source>
        <translation>Ders asistanı</translation>
    </message>
    <message>
        <source>Answers students&apos; questions from the syllabus, lecture notes and lab handouts.</source>
        <translation>Öğrencilerin sorularını ders izlencesi, ders notları ve laboratuvar föylerinden cevaplar.</translation>
    </message>
    <message>
        <source>Add the syllabus, lecture notes, lab handouts and announcements. Answers explain in plain language and name the lecture or page, so students can read on. The assistant says so when the course material doesn&apos;t cover a question.</source>
        <translation>Ders izlencesini, ders notlarını, laboratuvar föylerini ve duyuruları ekleyin. Cevaplar sade bir dille açıklar ve dersi ya da sayfayı belirtir, böylece öğrenciler okumaya devam edebilir. Ders materyali bir soruyu kapsamıyorsa asistan bunu söyler.</translation>
    </message>
    <message>
        <source>The course material doesn&apos;t cover this. Please ask the instructor or a teaching assistant.</source>
        <translation>Ders materyali bunu kapsamıyor. Lütfen dersin hocasına ya da bir araştırma görevlisine sorun.</translation>
    </message>
    <message>
        <source>How is the final grade calculated?</source>
        <translation>Dönem sonu notu nasıl hesaplanıyor?</translation>
    </message>
    <message>
        <source>What does activation energy mean?</source>
        <translation>Aktivasyon enerjisi ne demektir?</translation>
    </message>
    <message>
        <source>Which safety rules apply in the lab?</source>
        <translation>Laboratuvarda hangi güvenlik kuralları geçerli?</translation>
    </message>
    <message>
        <source>General Q&amp;A over documents</source>
        <translation>Belgeler üzerinden genel soru-cevap</translation>
    </message>
    <message>
        <source>Answers questions from any set of documents and names the passages it used.</source>
        <translation>Herhangi bir belge setinden soruları cevaplar ve kullandığı bölümleri belirtir.</translation>
    </message>
    <message>
        <source>A good start when no other template fits. Add the documents the assistant should know. It answers only from them, names the passages it used and says so when they don&apos;t cover a question.</source>
        <translation>Başka bir şablon uymadığında iyi bir başlangıç. Asistanın bilmesi gereken belgeleri ekleyin. Yalnızca onlardan cevap verir, kullandığı bölümleri belirtir ve belgeler bir soruyu kapsamıyorsa bunu söyler.</translation>
    </message>
    <message>
        <source>I couldn&apos;t find the answer to this in the documents.</source>
        <translation>Bu sorunun cevabını belgelerde bulamadım.</translation>
    </message>
    <message>
        <source>Who approves purchase requests?</source>
        <translation>Satın alma taleplerini kim onaylıyor?</translation>
    </message>
    <message>
        <source>How long is the warranty period?</source>
        <translation>Garanti süresi ne kadar?</translation>
    </message>
    <message>
        <source>What is the deadline for the annual report?</source>
        <translation>Yıllık raporun son teslim tarihi ne?</translation>
    </message>
    <message>
        <source>Maintenance manual assistant</source>
        <translation>Bakım el kitabı asistanı</translation>
    </message>
    <message>
        <source>Answers technicians&apos; questions from maintenance manuals, procedures and service bulletins.</source>
        <translation>Teknisyenlerin sorularını bakım el kitapları, prosedürler ve servis bültenlerinden cevaplar.</translation>
    </message>
    <message>
        <source>Add the manuals, procedures and service bulletins of the equipment. Answers are short, give procedures as numbered steps, name the manual page and repeat the safety warnings that apply. Evaluation checks values such as torques, intervals and part numbers exactly.</source>
        <translation>Ekipmanın el kitaplarını, prosedürlerini ve servis bültenlerini ekleyin. Cevaplar kısadır, prosedürleri numaralı adımlarla verir, el kitabının sayfasını belirtir ve geçerli güvenlik uyarılarını tekrarlar. Değerlendirme tork, periyot ve parça numarası gibi değerleri birebir kontrol eder.</translation>
    </message>
    <message>
        <source>The manuals don&apos;t cover this. Ask the maintenance supervisor before going ahead.</source>
        <translation>El kitapları bunu kapsamıyor. Devam etmeden önce bakım sorumlusuna danışın.</translation>
    </message>
    <message>
        <source>How often is the compressor oil changed?</source>
        <translation>Kompresör yağı ne sıklıkla değiştirilir?</translation>
    </message>
    <message>
        <source>Which torque is specified for the cylinder head bolts?</source>
        <translation>Silindir kapağı cıvataları için hangi tork belirtilmiş?</translation>
    </message>
    <message>
        <source>What does fault code E04 mean, and how is it cleared?</source>
        <translation>E04 arıza kodu ne anlama gelir ve nasıl giderilir?</translation>
    </message>
    <message>
        <source>Security operations (SOC) assistant</source>
        <translation>Güvenlik operasyonları (SOC) asistanı</translation>
    </message>
    <message>
        <source>Helps analysts with the team&apos;s runbooks, playbooks and alert descriptions.</source>
        <translation>Analistlere ekibin runbook&apos;ları, playbook&apos;ları ve alarm açıklamalarıyla yardım eder.</translation>
    </message>
    <message>
        <source>Add incident response runbooks, playbooks, alert descriptions and escalation policies. Answers follow the runbook&apos;s steps and name their sources; when the documents don&apos;t cover a case, the assistant says so instead of guessing. Keep logs with personal data out of the documents unless your policy allows it.</source>
        <translation>Olay müdahale runbook&apos;larını, playbook&apos;ları, alarm açıklamalarını ve eskalasyon politikalarını ekleyin. Cevaplar runbook&apos;un adımlarını izler ve kaynaklarını belirtir; belgeler bir durumu kapsamıyorsa asistan tahmin etmek yerine bunu söyler. Politikanız izin vermedikçe kişisel veri içeren kayıtları belgelere koymayın.</translation>
    </message>
    <message>
        <source>The runbooks don&apos;t cover this. Escalate as your incident response policy says.</source>
        <translation>Runbook&apos;lar bunu kapsamıyor. Olay müdahale politikanızın dediği gibi eskale edin.</translation>
    </message>
    <message>
        <source>What are the first steps when a phishing email is reported?</source>
        <translation>Bir oltalama e-postası bildirildiğinde ilk adımlar neler?</translation>
    </message>
    <message>
        <source>When is an incident raised to severity 1?</source>
        <translation>Bir olay ne zaman 1. önem derecesine yükseltilir?</translation>
    </message>
    <message>
        <source>How is a compromised account contained?</source>
        <translation>Ele geçirilmiş bir hesap nasıl sınırlandırılır?</translation>
    </message>
</context>
<context>
    <name>TeamPanel</name>
    <message>
        <source>Team</source>
        <translation>Takım</translation>
    </message>
    <message>
        <source>Offline</source>
        <translation>Çevrimdışı</translation>
    </message>
    <message>
        <source>MEMBERS</source>
        <translation>ÜYELER</translation>
    </message>
    <message>
        <source>Online</source>
        <translation>Çevrimiçi</translation>
    </message>
    <message>
        <source>Activity of this project is shared with the team.</source>
        <translation>Bu projedeki etkinlik takımla paylaşılıyor.</translation>
    </message>
    <message>
        <source>Your activity is sent when the connection is back.</source>
        <translation>Etkinliğiniz bağlantı geri gelince gönderilir.</translation>
    </message>
    <message>
        <source>Not connected to a team server. Your activity stays on this computer.</source>
        <translation>Bir takım sunucusuna bağlı değil. Etkinlikleriniz bu bilgisayarda kalır.</translation>
    </message>
    <message>
        <source>RECENT ACTIVITY</source>
        <translation>SON AKTİVİTE</translation>
    </message>
    <message>
        <source>%1 (you)</source>
        <translation>%1 (siz)</translation>
    </message>
    <message>
        <source>Training %1 %2</source>
        <translation>%1 %2 eğitiliyor</translation>
    </message>
    <message>
        <source>loss %1</source>
        <translation>kayıp %1</translation>
    </message>
    <message>
        <source>%1 left</source>
        <translation>%1 kaldı</translation>
    </message>
    <message>
        <source>Last seen %1</source>
        <translation>Son görülme %1</translation>
    </message>
    <message>
        <source>Not seen yet</source>
        <translation>Henüz görülmedi</translation>
    </message>
    <message>
        <source>Nothing yet</source>
        <translation>Henüz bir şey yok</translation>
    </message>
</context>
<context>
    <name>TemplateCard</name>
    <message>
        <source>Task template</source>
        <translation>Görev şablonu</translation>
    </message>
    <message>
        <source>Task template: %1</source>
        <translation>Görev şablonu: %1</translation>
    </message>
    <message>
        <source>Questions to try: %1</source>
        <translation>Denenecek sorular: %1</translation>
    </message>
</context>
<context>
    <name>TokensDialog</name>
    <message>
        <source>Tokens</source>
        <translation>Token&apos;lar</translation>
    </message>
    <message>
        <source>Loading the tokenizer…</source>
        <translation>Tokenizer yükleniyor…</translation>
    </message>
    <message>
        <source>Example lengths</source>
        <translation>Örnek uzunlukları</translation>
    </message>
    <message>
        <source>Example</source>
        <translation>Örnek</translation>
    </message>
    <message>
        <source>question</source>
        <translation>soru</translation>
    </message>
    <message>
        <source>answer (learned)</source>
        <translation>cevap (öğrenilen)</translation>
    </message>
    <message>
        <source>special token</source>
        <translation>özel token</translation>
    </message>
    <message>
        <source>cut off by the max length</source>
        <translation>max length&apos;te kesilen</translation>
    </message>
    <message>
        <source>Close</source>
        <translation>Kapat</translation>
    </message>
    <message>
        <source>The examples are not measured yet.</source>
        <translation>Örnekler henüz ölçülmedi.</translation>
    </message>
    <message>
        <source>Median %1 tokens, 95% of the examples under %2, longest %3. The red line is the max length (%4).</source>
        <translation>Ortanca %1 token, örneklerin %95&apos;i %2 altında, en uzun %3. Kırmızı çizgi max length (%4).</translation>
    </message>
    <message>
        <source>%1 tokens in its vocabulary</source>
        <translation>sözlüğünde %1 token</translation>
    </message>
    <message>
        <source>chat template</source>
        <translation>sohbet şablonu var</translation>
    </message>
    <message>
        <source>no chat template</source>
        <translation>sohbet şablonu yok</translation>
    </message>
    <message>
        <source>end of text: %1</source>
        <translation>metin sonu: %1</translation>
    </message>
    <message>
        <source>padding uses the end-of-text token</source>
        <translation>dolgu (padding) metin sonu token&apos;ını kullanıyor</translation>
    </message>
    <message>
        <source>%1 tokens: %2 question, %3 answer</source>
        <translation>%1 token: %2 soru, %3 cevap</translation>
    </message>
    <message>
        <source>cut at %1</source>
        <translation>%1&apos;de kesiliyor</translation>
    </message>
    <message>
        <source>(the rest of this long example is not shown)</source>
        <translation>(bu uzun örneğin devamı gösterilmiyor)</translation>
    </message>
</context>
<context>
    <name>TopBar</name>
    <message>
        <source>Assistant</source>
        <translation>Asistan</translation>
    </message>
    <message>
        <source>+ New assistant</source>
        <translation>+ Yeni asistan</translation>
    </message>
    <message>
        <source>System info</source>
        <translation>Sistem bilgileri</translation>
    </message>
    <message>
        <source>This computer, SSH servers and the team server</source>
        <translation>Bu bilgisayar, SSH sunucuları ve takım sunucusu</translation>
    </message>
    <message>
        <source>Team server settings</source>
        <translation>Takım sunucusu ayarları</translation>
    </message>
    <message>
        <source>Connect a server</source>
        <translation>Sunucu bağla</translation>
    </message>
    <message>
        <source>Train on your own computer or server over SSH</source>
        <translation>SSH ile kendi bilgisayarınızda veya sunucunuzda eğitin</translation>
    </message>
    <message>
        <source>Project: %1</source>
        <translation>Proje: %1</translation>
    </message>
    <message>
        <source>No assistants yet</source>
        <translation>Henüz asistan yok</translation>
    </message>
    <message>
        <source>Hardware unknown</source>
        <translation>Donanım bilinmiyor</translation>
    </message>
    <message>
        <source>GPU: %1 · %2</source>
        <translation>GPU: %1 · %2</translation>
    </message>
    <message>
        <source>Apple GPU (MPS)</source>
        <translation>Apple GPU (MPS)</translation>
    </message>
    <message>
        <source>CPU only</source>
        <translation>Yalnızca CPU</translation>
    </message>
    <message>
        <source>● Checking the server…</source>
        <translation>● Sunucu kontrol ediliyor…</translation>
    </message>
    <message>
        <source>● Connected to %1</source>
        <translation>● Bağlı: %1</translation>
    </message>
    <message>
        <source>● Connected to %1 servers</source>
        <translation>● %1 sunucuya bağlı</translation>
    </message>
    <message>
        <source>Details in System info</source>
        <translation>Ayrıntılar Sistem bilgileri&apos;nde</translation>
    </message>
    <message>
        <source>● Server unreachable</source>
        <translation>● Sunucuya ulaşılamıyor</translation>
    </message>
    <message>
        <source>Switch to the light theme</source>
        <translation>Açık temaya geç</translation>
    </message>
    <message>
        <source>Switch to the dark theme</source>
        <translation>Koyu temaya geç</translation>
    </message>
    <message>
        <source>● Connected to team server</source>
        <translation>● Takım sunucusuna bağlı</translation>
    </message>
    <message>
        <source>● Team server unreachable</source>
        <translation>● Takım sunucusuna ulaşılamıyor</translation>
    </message>
    <message>
        <source>● Team server not connected</source>
        <translation>● Takım sunucusuna bağlı değil</translation>
    </message>
    <message>
        <source>%1 · your profile</source>
        <translation>%1 · profiliniz</translation>
    </message>
    <message>
        <source>Your profile</source>
        <translation>Profiliniz</translation>
    </message>
</context>
<context>
    <name>TrainingSetup</name>
    <message>
        <source>Training</source>
        <translation>Eğitim</translation>
    </message>
    <message>
        <source>Check the settings, then start. Training runs in the background.</source>
        <translation>Ayarları kontrol edip başlatın. Eğitim arka planda çalışır.</translation>
    </message>
    <message>
        <source>Dataset</source>
        <translation>Veri seti</translation>
    </message>
    <message>
        <source>Base model</source>
        <translation>Temel model</translation>
    </message>
    <message>
        <source>Settings</source>
        <translation>Ayarlar</translation>
    </message>
    <message>
        <source>Developer mode</source>
        <translation>Geliştirici modu</translation>
    </message>
    <message>
        <source>Show and edit every training setting instead of choosing a preset.</source>
        <translation>Hazır ayar seçmek yerine tüm eğitim ayarlarını göster ve düzenle.</translation>
    </message>
    <message>
        <source>Fast</source>
        <translation>Hızlı</translation>
    </message>
    <message>
        <source>Balanced</source>
        <translation>Dengeli</translation>
    </message>
    <message>
        <source>Best quality</source>
        <translation>En iyi kalite</translation>
    </message>
    <message>
        <source>This computer</source>
        <translation>Bu bilgisayar</translation>
    </message>
    <message>
        <source>Train on</source>
        <translation>Eğitim yeri</translation>
    </message>
    <message>
        <source>Check again</source>
        <translation>Yeniden kontrol et</translation>
    </message>
    <message>
        <source>Set up Tunehive there</source>
        <translation>Tunehive&apos;ı oraya kur</translation>
    </message>
    <message>
        <source>Download it on the server</source>
        <translation>Sunucu indirsin</translation>
    </message>
    <message>
        <source>Send from this computer</source>
        <translation>Bu bilgisayardan gönder</translation>
    </message>
    <message>
        <source>QLoRA (4-bit, needs an NVIDIA GPU)</source>
        <translation>QLoRA (4-bit, NVIDIA GPU gerekir)</translation>
    </message>
    <message>
        <source>LoRA</source>
        <translation>LoRA</translation>
    </message>
    <message>
        <source>Use less memory, about 30% slower</source>
        <translation>Daha az bellek kullanır, yaklaşık %30 daha yavaş</translation>
    </message>
    <message>
        <source>Method</source>
        <translation>Yöntem</translation>
    </message>
    <message>
        <source>Epochs</source>
        <translation>Epoch</translation>
    </message>
    <message>
        <source>Batch size</source>
        <translation>Batch boyutu</translation>
    </message>
    <message>
        <source>Max length (tokens)</source>
        <translation>Maks. uzunluk (token)</translation>
    </message>
    <message>
        <source>Learning rate</source>
        <translation>Öğrenme oranı</translation>
    </message>
    <message>
        <source>LoRA rank</source>
        <translation>LoRA rank (r)</translation>
    </message>
    <message>
        <source>Gradient checkpointing</source>
        <translation>Gradient checkpointing</translation>
    </message>
    <message>
        <source>Look at the tokens</source>
        <translation>Token&apos;lara bak</translation>
    </message>
    <message>
        <source>Start training</source>
        <translation>Eğitimi başlat</translation>
    </message>
    <message>
        <source>The %1 template suggests base models of %2 to %3 parameters.</source>
        <translation>%1 şablonu %2 ile %3 parametre arası temel modeller öneriyor.</translation>
    </message>
    <message>
        <source>The chosen model is outside this range.</source>
        <translation>Seçilen model bu aralığın dışında.</translation>
    </message>
    <message>
        <source>A quick first try: one pass over the data, a small adapter.</source>
        <translation>Hızlı bir ilk deneme: veri üzerinden tek tur, küçük bir adaptör.</translation>
    </message>
    <message>
        <source>A good default: two passes, a medium adapter.</source>
        <translation>İyi bir varsayılan: iki tur, orta boy bir adaptör.</translation>
    </message>
    <message>
        <source>More passes and a larger adapter; stops early when the validation loss stops improving. Takes longest.</source>
        <translation>Daha fazla tur ve daha büyük bir adaptör; doğrulama loss&apos;u iyileşmeyi bırakınca erken durur. En uzun süren seçenek.</translation>
    </message>
    <message>
        <source>%1 · %2 epochs · batch %3 · max length %4 · LoRA rank %5</source>
        <translation>%1 · %2 epoch · batch %3 · max length %4 · LoRA rank %5</translation>
    </message>
    <message>
        <source>Advanced settings</source>
        <translation>Gelişmiş ayarlar</translation>
    </message>
    <message>
        <source>(%1 changed)</source>
        <translation>(%1 değişti)</translation>
    </message>
    <message>
        <source>online</source>
        <translation>çevrimiçi</translation>
    </message>
    <message>
        <source>offline</source>
        <translation>çevrimdışı</translation>
    </message>
    <message>
        <source>Server: %1 (%2)</source>
        <translation>Sunucu: %1 (%2)</translation>
    </message>
    <message>
        <source>My server over SSH: %1</source>
        <translation>SSH ile kendi sunucum: %1</translation>
    </message>
    <message>
        <source>Looking for %1 on the server…</source>
        <translation>%1 sunucuda aranıyor…</translation>
    </message>
    <message>
        <source>The server is downloading %1 from Hugging Face. Large models take a while…</source>
        <translation>Sunucu %1 modelini Hugging Face&apos;ten indiriyor. Büyük modeller biraz sürer…</translation>
    </message>
    <message>
        <source>Sending %1 to the server…</source>
        <translation>%1 sunucuya gönderiliyor…</translation>
    </message>
    <message>
        <source>The base model is on the server.</source>
        <translation>Temel model sunucuda hazır.</translation>
    </message>
    <message>
        <source>The server has another revision of the base model. Send it again to train on exactly the chosen one.</source>
        <translation>Sunucuda temel modelin başka bir revizyonu var. Tam olarak seçilen revizyonla eğitmek için tekrar gönderin.</translation>
    </message>
    <message>
        <source>The base model is in the server&apos;s Hugging Face cache.</source>
        <translation>Temel model sunucunun Hugging Face önbelleğinde var.</translation>
    </message>
    <message>
        <source>The server does not have %1 yet.</source>
        <translation>Sunucuda henüz %1 yok.</translation>
    </message>
    <message>
        <source>Free disk space there: %1.</source>
        <translation>Oradaki boş disk alanı: %1.</translation>
    </message>
    <message>
        <source>Connecting to %1…</source>
        <translation>%1 sunucusuna bağlanılıyor…</translation>
    </message>
    <message>
        <source>Installing uv on %1, then Tunehive. The first time, the server downloads PyTorch and the other dependencies; this can take several minutes…</source>
        <translation>%1 üzerine önce uv, sonra Tunehive kuruluyor. İlk seferde sunucu PyTorch&apos;u ve diğer bağımlılıkları indirir; bu birkaç dakika sürebilir…</translation>
    </message>
    <message>
        <source>Installing Tunehive on %1. The first time, the server downloads PyTorch and the other dependencies; this can take several minutes…</source>
        <translation>Tunehive %1 üzerine kuruluyor. İlk seferde sunucu PyTorch&apos;u ve diğer bağımlılıkları indirir; bu birkaç dakika sürebilir…</translation>
    </message>
    <message>
        <source>Install uv and Tunehive</source>
        <translation>uv ve Tunehive&apos;ı kur</translation>
    </message>
    <message>
        <source>Ready: %1, Tunehive %2.</source>
        <translation>Hazır: %1, Tunehive %2.</translation>
    </message>
    <message>
        <source>Ready, but without an NVIDIA GPU: only LoRA, and slowly. Tunehive %2.</source>
        <translation>Hazır, ama NVIDIA GPU yok: yalnızca LoRA, o da yavaş. Tunehive %2.</translation>
    </message>
    <message>
        <source>The server runs other code of this version; set it up again to update it.</source>
        <translation>Sunucu bu sürümün farklı bir kodunu çalıştırıyor; güncellemek için yeniden kurun.</translation>
    </message>
    <message>
        <source>%1 rows</source>
        <translation>%1 satır</translation>
    </message>
    <message>
        <source>Not chosen</source>
        <translation>Seçilmedi</translation>
    </message>
    <message>
        <source>Choose a model to see the estimate.</source>
        <translation>Tahmini görmek için bir model seçin.</translation>
    </message>
    <message>
        <source>choose a dataset</source>
        <translation>bir veri seti seçin</translation>
    </message>
    <message>
        <source>choose a base model</source>
        <translation>bir temel model seçin</translation>
    </message>
    <message>
        <source>create an assistant</source>
        <translation>bir asistan oluşturun</translation>
    </message>
    <message>
        <source>choose a model from Hugging Face (a server can&apos;t see this computer&apos;s folders)</source>
        <translation>Hugging Face&apos;ten bir model seçin (sunucu bu bilgisayarın klasörlerini göremez)</translation>
    </message>
    <message>
        <source>wait until the server is checked and ready</source>
        <translation>sunucunun kontrol edilip hazır olmasını bekleyin</translation>
    </message>
    <message>
        <source>get the base model onto the server</source>
        <translation>temel modeli sunucuya aktarın</translation>
    </message>
    <message>
        <source>Before you start: %1.</source>
        <translation>Başlamadan önce: %1.</translation>
    </message>
    <message>
        <source>Counting the tokens in each example…</source>
        <translation>Her örnekteki token sayısı hesaplanıyor…</translation>
    </message>
    <message>
        <source>The examples could not be measured with this model&apos;s tokenizer.</source>
        <translation>Örnekler bu modelin tokenizer&apos;ı ile ölçülemedi.</translation>
    </message>
    <message>
        <source>All %1 examples fit in %2 tokens.</source>
        <translation>%1 örneğin tamamı %2 tokena sığıyor.</translation>
    </message>
    <message>
        <source>%1 of %2 examples (%3%) are longer than %4 tokens: the end of their answer is cut off in training.</source>
        <translation>%2 örneğin %1 tanesi (%%3) %4 tokendan uzun: eğitimde cevaplarının sonu kesilir.</translation>
    </message>
    <message>
        <source>In %1 of them the question alone fills the limit, so the model learns nothing from them.</source>
        <translation>Bunların %1 tanesinde soru tek başına sınırı dolduruyor; model bunlardan hiçbir şey öğrenmez.</translation>
    </message>
    <message>
        <source>%1 tokens would keep 95% of the examples whole.</source>
        <translation>%1 token, örneklerin %95&apos;ini eksiksiz tutar.</translation>
    </message>
</context>
<context>
    <name>TrainingView</name>
    <message>
        <source>Training</source>
        <translation>Eğitim</translation>
    </message>
    <message>
        <source>No run is open. Start one on the Prepare screen, or open a recent run.</source>
        <translation>Açık bir eğitim yok. Hazırla ekranından başlatın ya da son eğitimlerden birini açın.</translation>
    </message>
    <message>
        <source>Cancel training</source>
        <translation>Eğitimi iptal et</translation>
    </message>
    <message>
        <source>New run</source>
        <translation>Yeni çalışma</translation>
    </message>
    <message>
        <source>Run again with these settings</source>
        <translation>Bu ayarlarla tekrar eğit</translation>
    </message>
    <message>
        <source>A new run with the same dataset, base model and settings, to change one thing.</source>
        <translation>Aynı veri seti, temel model ve ayarlarla yeni bir eğitim; tek bir şeyi değiştirip denemek için.</translation>
    </message>
    <message>
        <source>Evaluate this run</source>
        <translation>Bu run&apos;ı değerlendir</translation>
    </message>
    <message>
        <source>Try it</source>
        <translation>Dene</translation>
    </message>
    <message>
        <source>Ask your own questions and compare with the base model.</source>
        <translation>Kendi sorularınızı sorun ve temel modelle karşılaştırın.</translation>
    </message>
    <message>
        <source>Dataset</source>
        <translation>Veri seti</translation>
    </message>
    <message>
        <source>Base model</source>
        <translation>Temel model</translation>
    </message>
    <message>
        <source>GPU memory</source>
        <translation>GPU belleği</translation>
    </message>
    <message>
        <source>Hyperparameters</source>
        <translation>Hiperparametreler</translation>
    </message>
    <message>
        <source>Name</source>
        <translation>Ad</translation>
    </message>
    <message>
        <source>Value</source>
        <translation>Değer</translation>
    </message>
    <message>
        <source>Cancelling…</source>
        <translation>İptal ediliyor…</translation>
    </message>
    <message>
        <source>Run %1</source>
        <translation>Çalışma %1</translation>
    </message>
    <message>
        <source>Loading the dataset and the model…</source>
        <translation>Veri seti ve model yükleniyor…</translation>
    </message>
    <message>
        <source>Training finished.</source>
        <translation>Eğitim tamamlandı.</translation>
    </message>
    <message>
        <source>Training was cancelled.</source>
        <translation>Eğitim iptal edildi.</translation>
    </message>
    <message>
        <source>Training failed: %1</source>
        <translation>Eğitim başarısız oldu: %1</translation>
    </message>
    <message>
        <source>instruction</source>
        <translation>talimat</translation>
    </message>
    <message>
        <source>chat</source>
        <translation>sohbet</translation>
    </message>
    <message>
        <source>%1 rows · %2 format</source>
        <translation>%1 satır · %2 formatı</translation>
    </message>
    <message>
        <source>Step %1 / %2</source>
        <translation>Adım %1 / %2</translation>
    </message>
    <message>
        <source>Epoch %1</source>
        <translation>Epoch %1</translation>
    </message>
    <message>
        <source>About %1 left</source>
        <translation>Kalan süre ≈ %1</translation>
    </message>
    <message>
        <source>Took %1</source>
        <translation>Süre: %1</translation>
    </message>
    <message>
        <source>Train loss %1</source>
        <translation>Train loss %1</translation>
    </message>
    <message>
        <source>LoRA rank</source>
        <translation>LoRA rank (r)</translation>
    </message>
    <message>
        <source>LoRA alpha</source>
        <translation>LoRA alpha</translation>
    </message>
    <message>
        <source>Dropout</source>
        <translation>Dropout</translation>
    </message>
    <message>
        <source>Learning rate</source>
        <translation>Öğrenme oranı</translation>
    </message>
    <message>
        <source>Epochs</source>
        <translation>Epoch</translation>
    </message>
    <message>
        <source>Batch size</source>
        <translation>Batch boyutu</translation>
    </message>
    <message>
        <source>Gradient accumulation</source>
        <translation>Gradyan biriktirme</translation>
    </message>
    <message>
        <source>Max length</source>
        <translation>Maks. uzunluk</translation>
    </message>
    <message>
        <source>Seed</source>
        <translation>Seed</translation>
    </message>
    <message>
        <source>Gradient checkpointing</source>
        <translation>Gradient checkpointing</translation>
    </message>
    <message>
        <source>Max steps</source>
        <translation>Maks. adım</translation>
    </message>
    <message>
        <source>LoRA targets</source>
        <translation>LoRA hedefleri</translation>
    </message>
    <message>
        <source>on</source>
        <translation>açık</translation>
    </message>
    <message>
        <source>off</source>
        <translation>kapalı</translation>
    </message>
</context>
<context>
    <name>TryDialog</name>
    <message>
        <source>Try run %1</source>
        <translation>%1 eğitimini dene</translation>
    </message>
    <message>
        <source>Ask your own questions, one per line. The base model and the trained model answer the same way evaluation does (greedy decoding), so you see what training changed. Answers stay on this computer.</source>
        <translation>Kendi sorularınızı her satıra bir tane yazın. Temel model ve eğitilmiş model, değerlendirmedeki gibi (greedy decoding) cevaplar; böylece eğitimin neyi değiştirdiğini görürsünüz. Cevaplar bu bilgisayarda kalır.</translation>
    </message>
    <message>
        <source>One question per line</source>
        <translation>Her satıra bir soru</translation>
    </message>
    <message>
        <source>Max new tokens</source>
        <translation>En fazla yeni token</translation>
    </message>
    <message>
        <source>Stop</source>
        <translation>Durdur</translation>
    </message>
    <message>
        <source>Answer</source>
        <translation>Cevapla</translation>
    </message>
    <message>
        <source>Write at least one question.</source>
        <translation>En az bir soru yazın.</translation>
    </message>
    <message>
        <source>Loading the model and answering… %1</source>
        <translation>Model yükleniyor ve cevaplanıyor… %1</translation>
    </message>
    <message>
        <source>Stopped.</source>
        <translation>Durduruldu.</translation>
    </message>
    <message>
        <source>Answered in %1.</source>
        <translation>%1 içinde cevaplandı.</translation>
    </message>
    <message>
        <source>Stopping…</source>
        <translation>Durduruluyor…</translation>
    </message>
    <message>
        <source>Base model</source>
        <translation>Temel model</translation>
    </message>
    <message>
        <source>Trained</source>
        <translation>Eğitilmiş</translation>
    </message>
</context>
<context>
    <name>UpdatesCard</name>
    <message>
        <source>Tunehive version</source>
        <translation>Tunehive sürümü</translation>
    </message>
    <message>
        <source>Check for updates</source>
        <translation>Güncellemeleri denetle</translation>
    </message>
    <message>
        <source>Update and restart</source>
        <translation>Güncelle ve yeniden başlat</translation>
    </message>
    <message>
        <source>Studio runs from a source folder. Update it there with git pull; an installed Studio can update itself here.</source>
        <translation>Studio bir kaynak klasöründen çalışıyor. Orada git pull ile güncelleyin; kurulu bir Studio kendini buradan güncelleyebilir.</translation>
    </message>
    <message>
        <source>Version %1 · %2 · installed %3</source>
        <translation>Sürüm %1 · %2 · %3 kuruldu</translation>
    </message>
    <message>
        <source>commit unknown</source>
        <translation>commit bilinmiyor</translation>
    </message>
    <message>
        <source>at an unknown time</source>
        <translation>bilinmeyen bir zamanda</translation>
    </message>
    <message>
        <source>Checking GitHub for a new version…</source>
        <translation>GitHub&apos;da yeni sürüm aranıyor…</translation>
    </message>
    <message>
        <source>Studio is up to date.</source>
        <translation>Studio güncel.</translation>
    </message>
    <message>
        <source>A new version is ready: %1 changes.</source>
        <translation>Yeni bir sürüm hazır: %1 değişiklik.</translation>
    </message>
    <message>
        <source>…and %1 more</source>
        <translation>…ve %1 tane daha</translation>
    </message>
    <message>
        <source>Updating: Studio closes now and opens again when it is done.</source>
        <translation>Güncelleniyor: Studio şimdi kapanacak ve bitince yeniden açılacak.</translation>
    </message>
</context>
<context>
    <name>WelcomePage</name>
    <message>
        <source>Welcome to Tunehive Studio</source>
        <translation>Tunehive Studio&apos;ya hoş geldiniz</translation>
    </message>
    <message>
        <source>A project holds your assistants, their training runs and versions. Open an existing project folder or create a new one.</source>
        <translation>Bir proje; asistanlarınızı, eğitim çalışmalarını ve sürümlerini bir arada tutar. Var olan bir proje klasörünü açın ya da yeni bir proje oluşturun.</translation>
    </message>
    <message>
        <source>Open project…</source>
        <translation>Proje aç…</translation>
    </message>
    <message>
        <source>Create project…</source>
        <translation>Proje oluştur…</translation>
    </message>
    <message>
        <source>Open project folder</source>
        <translation>Proje klasörünü aç</translation>
    </message>
    <message>
        <source>Choose a folder for the project</source>
        <translation>Proje için bir klasör seçin</translation>
    </message>
    <message>
        <source>Create project</source>
        <translation>Proje oluştur</translation>
    </message>
    <message>
        <source>Project name:</source>
        <translation>Proje adı:</translation>
    </message>
</context>
</TS>
