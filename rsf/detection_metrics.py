"""
Arıza tespiti ölçütleri: filtrenin paket kararları ile gerçek arıza etiketleri karşılaştırılır.

"Pozitif" = paket reddedildi (kapıdan döndü / güven düşük). "Gerçek pozitif" = arızalı
paket reddedildi. Kesinti (outage) paketleri hiç ulaşmadığı için değerlendirmeye girmez.
"""


def detection_scores(decisions, labels):
    """
    decisions : {(sensor_id, packet_id): True=uygulandı / False=reddedildi}
    labels    : {(sensor_id, packet_id): arıza türü veya None}
    Döndürür  : sözlük tp, fp, fn, tn, precision, recall, false_alarm_rate
    """
    tp = fp = fn = tn = 0
    for key, accepted in decisions.items():
        kind = labels.get(key)
        faulty = kind is not None and "outage" not in kind
        rejected = not accepted
        if rejected and faulty:
            tp += 1
        elif rejected and not faulty:
            fp += 1
        elif not rejected and faulty:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    far = fp / (fp + tn) if fp + tn else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
            "recall": recall, "false_alarm_rate": far}
