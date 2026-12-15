# تقرير مراجعة واستكمال المشروع

## Phase 1 — Project Audit

تم فحص بنية المشروع والملفات الأساسية والنوت بوك والنتائج المحفوظة.

### ما كان سليمًا وتم الحفاظ عليه

- تقسيم Train/Test بنسبة 80/20 وبشكل Stratified قبل تركيب أي
  Preprocessing أو SMOTE، لذلك لا يوجد Data Leakage من الـ Test Set
  إلى التدريب.
- الـ Preprocessing موجود داخل Pipeline واحد: Median Imputation
  وStandard Scaling للمتغيرات الرقمية، وMost-Frequent Imputation
  وOne-Hot Encoding للمتغيرات الفئوية.
- مقارنة Logistic Regression وRandom Forest في ثلاث صور: عادية،
  و`class_weight`، وSMOTE داخل Imbalanced-learn Pipeline.
- ضبط Hyperparameters باستخدام `GridSearchCV` و5-Fold Stratified
  Cross-Validation على بيانات التدريب فقط، وباستخدام F1.
- اختيار النموذج النهائي بناءً على Cross-Validated F1، ثم تقرير
  النتائج على Held-out Test Set.
- حفظ الـ Pipeline الكامل، وليس النموذج وحده، في
  `model/churn_model.pkl`.
- النتائج المحفوظة متسقة بين النوت بوك و`reports/metrics.json`
  و`reports/model_comparison.csv` وREADME.

### النتائج الحقيقية المحفوظة

- النموذج النهائي: Random Forest (tuned).
- Accuracy: 0.762
- Precision: 0.538
- Recall: 0.746
- F1: 0.625
- ROC-AUC: 0.841
- Confusion Matrix: TN=795، FP=240، FN=95، TP=279.

لم يتم تغيير أي نتيجة أو إعادة تدريب النموذج لمجرد تحسين الأرقام.

### ملاحظات منهجية للمناقشة

- جدول مقارنة النماذج يعرض أداء كل المرشحين على الـ Test Set بغرض
  التقرير والمقارنة، لكن اختيار النموذج النهائي نفسه تم بالـ
  Cross-Validation على بيانات التدريب.
- SMOTE يعمل بعد One-Hot Encoding داخل الـ Pipeline، لذلك العينات
  الصناعية قد تحتوي قيمًا كسرية لمتغيرات فئوية مشفرة. هذه ملاحظة
  منهجية معروفة، وليست Data Leakage لأن SMOTE لا يرى الـ Test Set.
- Scaling ليس ضروريًا لـ Random Forest، لكنه غير ضار هنا ويحافظ على
  Pipeline موحد قابل للمقارنة مع Logistic Regression.
- العلاقات المعروضة في الـ Dashboard ارتباطات تاريخية، وليست
  إثباتًا لعلاقة سببية.

## Phase 2 — Fixing Existing Code

- إضافة تحقق من قيمة الـ Threshold في `model/predict.py`.
- التأكد أن `inference()` تستقبل عميلًا واحدًا فقط بدل تجاهل الصفوف
  الإضافية بصمت.
- استخراج احتمال Churn بناءً على `model.classes_` بدل افتراض أن
  العمود الثاني هو دائمًا فئة Churn.
- رفض القيم الرقمية السالبة غير المنطقية في
  `model/preprocess.py`، مع الحفاظ على إمكانية معالجة
  `TotalCharges` الفارغة بالـ Median Imputation داخل الـ Pipeline.
- جعل `train.py` يولّد رسم Confusion Matrix
  `reports/06_confusion_matrix.png`؛ كان هذا الرسم يولّد من النوت بوك
  فقط.
- ترتيب `model_comparison.csv` تنازليًا حسب F1 عند إعادة التدريب،
  بما يطابق النوت بوك.
- إضافة Timeout عند تنزيل الداتا في `train.py`.

## Phase 3 — Improving Streamlit UI

تم تطوير `app.py` إلى تطبيق بثلاثة تبويبات:

1. **Dashboard:** ملخص الداتا، النموذج النهائي، Metrics، رسوم توزيع
   الـ Churn وTenure والعقد والخدمة وطريقة الدفع، وKey Insights
   محسوبة من الداتا الفعلية.
2. **Predict:** إدخال بيانات العميل في مجموعات واضحة، زر تنبؤ،
   النتيجة، احتمال الـ Churn، الـ Threshold المستخدم، وتوصية عملية.
3. **Model performance:** Metrics، Confusion Matrix، جدول مقارنة
   النماذج، رسم مقارنة، ورسم Monthly Charges.

كما تم منع تركيبات إدخال غير منطقية: عند اختيار عدم وجود إنترنت
تصبح الخدمات الإضافية `No internet service`، وعند اختيار عدم وجود
هاتف تصبح الخطوط المتعددة `No phone service`.

## Phase 4 — Documentation

- تحديث `README.md` بشرح تبويبات التطبيق، Python 3.12، خطوات
  الاختبار، وخطوات النشر التفصيلية.
- تنظيف `CONTRIBUTIONS.md` وترك الأسماء وحسابات GitHub والمسؤوليات
  فارغة لملئها بالبيانات الحقيقية؛ لم يتم اختراع أي بيانات فريق.
- تثبيت إصدار `matplotlib` في `requirements.txt` بدل تركه مفتوحًا،
  مع تنبيه لتوافق `scikit-learn` و`joblib` مع ملف الموديل.

## Phase 5 — GitHub Preparation

- تحديث `.gitignore` لاستبعاد البيئة الافتراضية والملفات المؤقتة
  والأسرار ونسخة الداتا المحلية.
- إزالة استبعاد `model/*.pkl` حتى لا يختفي الموديل المطلوب عند رفع
  المشروع أو نشره.
- ملفات `reports/` والموديل و`.streamlit/config.toml` مطلوبة للنشر
  ويجب التأكد من وجودها في أول Commit.

## Phase 6 — Deployment Preparation

- إضافة `.streamlit/config.toml` لإعدادات المظهر والتشغيل.
- توثيق اختيار Python 3.12 وملف التشغيل `app.py` في README.
- لم يتم ادعاء نشر التطبيق؛ النشر الفعلي يحتاج حساب GitHub وحساب
  Streamlit Cloud الخاصين بالفريق.

## Phase 7 — Final Testing

تم الاختبار فعليًا على Python 3.12 بعد تثبيت `requirements.txt` في
بيئة افتراضية نظيفة داخل مجلد العمل:

- نجح تحميل `model/churn_model.pkl` كـ Pipeline كامل.
- نجح `prepare_input()` في الحفاظ على ترتيب الـ 19 Feature.
- نجح `inference()` في إرجاع Prediction وLabel واحتمال بين 0 و1.
- نجح رفض Threshold غير صالح.
- نجحت اختبارات الوحدة الثلاثة:
  `python -m unittest discover -s tests -v`.
- نجح تشغيل واجهة Streamlit عبر `AppTest` من غير Exceptions،
  ونجح الضغط على زر **Predict churn** وظهور النتيجة والاحتمالية.
- نجح تشغيل سيرفر Streamlit محليًا والوصول إلى Health Endpoint.

أثناء الاختبار ظهرت مشكلة توافق حقيقية: أحدث إصدار من PyArrow، وهو
اعتماد غير مباشر لـ Streamlit لعرض الجداول والرسوم، يتطلب NumPy 2،
بينما المشروع مثبت على NumPy 1.26.4 لتوافق الموديل. تم إصلاحها
بتثبيت `pyarrow==17.0.0` في `requirements.txt` وإعادة الاختبار
بنجاح.

## ما يحتاج تدخل الفريق

1. ملء أسماء الأعضاء وحسابات GitHub والمسؤوليات الحقيقية في
   `CONTRIBUTIONS.md`.
2. إنشاء مستودع GitHub ورفع المشروع بحسابات الفريق.
3. إنشاء التطبيق على Streamlit Community Cloud واختيار Python 3.12.
4. إضافة رابط الـ Demo الحقيقي إلى README بعد نجاح النشر.
