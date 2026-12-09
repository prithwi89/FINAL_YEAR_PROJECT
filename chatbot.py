"""AI maintenance chatbot (report Sec. 6.4): knowledge base + dialogue on top of the model output.

Works offline with the rule-based engine below. If ANTHROPIC_API_KEY is set and the `anthropic`
package is installed, free-form follow-up questions are answered by an LLM that is given the
detections and the knowledge base as context (model name via CHATBOT_MODEL)."""
import os
from config import PRIORITY

KB = {
    "Electrical-damage": {
        "what": "an electrical fault such as a hot spot, failed bypass diode, damaged cell or faulty connector",
        "causes": ["Failed bypass diode or cell-level hot spots", "Loose, corroded or burnt connectors / wiring",
                   "Cell cracks or solder-bond failure", "Potential-induced degradation or ageing"],
        "fix": ["Do NOT touch the panel or wiring; treat it as live.",
                "Shut the string down following the plant's isolation procedure.",
                "Have a qualified electrician inspect it (thermal camera and I-V curve test).",
                "Repair the connector/diode, or replace the module (check warranty)."],
        "prevent": ["Periodic thermal inspection", "Connector and wiring checks during maintenance",
                    "Monitor per-string output for sudden drops", "Surge protection and proper earthing"],
        "urgency": "HIGH - safety and fire risk; act first."},
    "Physical-Damage": {
        "what": "physical damage such as cracked glass, a broken frame or impact marks",
        "causes": ["Hail or flying debris", "Thermal stress and mechanical load (wind/snow)",
                   "Mishandling during installation or cleaning", "Manufacturing defects"],
        "fix": ["Keep away from broken glass; exposed cells can still be live.",
                "Isolate the affected module/string.", "Photograph the damage for warranty/insurance claims.",
                "Replace the module - cracked glass lets moisture in and leads to electrical faults."],
        "prevent": ["Impact-resistant, certified modules", "Trim nearby trees and clear debris",
                    "Use safe handling and cleaning methods (no walking on panels)"],
        "urgency": "HIGH - damage tends to get worse and can become an electrical hazard."},
    "Bird-drop": {
        "what": "bird droppings on the surface",
        "causes": ["Birds perching or nesting near the array", "Low tilt angle, so droppings stay on the glass"],
        "fix": ["Soften with water first; do not scrape dried droppings.",
                "Wipe with a soft brush or sponge, clean water and mild non-abrasive soap.",
                "Clean in the early morning or evening when panels are cool.",
                "Check the spot afterwards - local shading can cause a hot spot."],
        "prevent": ["Bird spikes or deflectors on frames and edges", "Mesh to stop nesting under panels",
                    "Regular inspection of the affected rows"],
        "urgency": "MEDIUM - localized shading can reduce output and heat the cell."},
    "Snow-Covered": {
        "what": "snow covering the panel",
        "causes": ["Snowfall combined with a low tilt angle", "Cold weather that keeps snow from sliding off"],
        "fix": ["Wait for it to melt or slide off where it is safe.",
                "Use a soft snow rake/broom from the ground; no sharp tools or hot water.",
                "Do not climb onto the array."],
        "prevent": ["Steeper tilt angle in snowy regions", "Keep the lower edge clear so snow can slide off"],
        "urgency": "LOW-MEDIUM - output is reduced but there is no damage; clear it safely."},
    "Dusty": {
        "what": "dust or soiling on the surface",
        "causes": ["Dry, dusty weather and wind", "Nearby construction, roads or farming", "Pollen; long gaps without rain"],
        "fix": ["Rinse with clean water or use a soft brush/squeegee.", "Clean when the panel is cool.",
                "Avoid abrasive tools and harsh chemicals."],
        "prevent": ["Clean on a regular schedule (more often in dry seasons)", "Slightly steeper tilt where possible",
                    "Keep the surrounding ground covered to reduce dust"],
        "urgency": "LOW-MEDIUM - steady energy loss; schedule cleaning."},
    "Clean": {
        "what": "no visible defect",
        "causes": [], "fix": ["No action needed."],
        "prevent": ["Continue regular visual inspection and scheduled cleaning"],
        "urgency": "NONE"},
}

KEYWORDS = {"Dusty": ["dust", "soil", "dirt"], "Bird-drop": ["bird", "dropping"], "Snow-Covered": ["snow"],
            "Physical-Damage": ["physical", "crack", "broken", "damage"],
            "Electrical-damage": ["electrical", "hot spot", "hotspot", "wiring", "diode"]}
INTENTS = [("urgency", ["urgent", "priority", "serious", "severe", "how bad", "critical", "first", "danger", "safe", "risk"]),
           ("prevent", ["prevent", "avoid", "future", "again", "preventive"]),
           ("causes", ["why", "cause", "reason", "how did", "due to"]),
           ("loss", ["loss", "efficiency", "output", "power", "energy"]),
           ("fix", ["fix", "clean", "repair", "remedy", "what should", "what do", "action", "solve", "corrective",
         "how to", "how can", "suggest", "recommend", "advice", "advise"])]


class MaintenanceChatbot:
    def __init__(self, detected_scores=None, use_llm=True):
        """detected_scores: {label: confidence} for the detected labels."""
        self.set_detections(detected_scores or {})
        self.use_llm = use_llm and bool(os.environ.get("ANTHROPIC_API_KEY"))

    def set_detections(self, scores):
        self.scores = dict(scores)
        self.labels = sorted(scores, key=lambda c: PRIORITY.index(c))

    # ---------- public API ----------
    def summary(self):
        if not self.labels:
            return "No inspection result yet. Upload a panel image first."
        parts = [f"**{c}** ({self.scores[c]:.0%} confidence) - {KB[c]['what']}" for c in self.labels]
        first = self.labels[0]
        return ("Inspection result:\n- " + "\n- ".join(parts) +
                f"\n\nPriority: deal with **{first}** first. Urgency: {KB[first]['urgency']}\n"
                "Ask me about causes, corrective actions, prevention, urgency or energy loss.")

    def ask(self, question):
        if not self.labels:
            return "I have no detection result yet - please upload a panel image first."
        if self.use_llm:
            try:
                return self._llm(question)
            except Exception as e:
                print("[chatbot] LLM unavailable, using rule-based answer:", e)
        return self._rules(question)

    # ---------- rule-based engine ----------
    def _focus(self, q):
        hit = [c for c in self.labels if any(k in q for k in KEYWORDS.get(c, []))]
        return hit or self.labels

    def _rules(self, question):
        q = question.lower()
        intent = next((name for name, kws in INTENTS if any(k in q for k in kws)), None)
        if intent is None:
            return self.summary()
        out = []
        for c in self._focus(q):
            kb = KB[c]
            if intent == "causes":
                body = "Likely causes: " + "; ".join(kb["causes"]) if kb["causes"] else "Nothing to report."
            elif intent == "fix":
                body = "Corrective actions:\n" + "\n".join(f"  {i}. {s}" for i, s in enumerate(kb["fix"], 1))
            elif intent == "prevent":
                body = "Preventive measures: " + "; ".join(kb["prevent"])
            elif intent == "urgency":
                body = f"Urgency: {kb['urgency']}"
            else:
                body = ("Output impact: " + kb["urgency"] +
                        " The size of the loss depends on how much of the panel/string is affected; "
                        "compare string output before and after cleaning or repair to measure it.")
            out.append(f"**{c}** ({self.scores[c]:.0%})\n{body}")
        return "\n\n".join(out)

    # ---------- optional LLM ----------
    def _llm(self, question):
        import anthropic
        ctx = "\n".join(f"- {c} (confidence {self.scores[c]:.2f}): {KB[c]}" for c in self.labels)
        msg = anthropic.Anthropic().messages.create(
            model=os.environ.get("CHATBOT_MODEL", "claude-sonnet-5-5"), max_tokens=500,
            system=("You are a solar-panel maintenance assistant. Use the detected defects and the knowledge base "
                    "below. Be concise and practical, put safety first, and say when an on-site expert is needed.\n"
                    "Detected defects:\n" + ctx),
            messages=[{"role": "user", "content": question}])
        return msg.content[0].text
