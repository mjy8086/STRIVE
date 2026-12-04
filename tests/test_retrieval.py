from strive.retrieval import IDFReportRetriever
from strive.schemas import RetrievalRecord


def test_retrieval_prefers_exact_profile_over_profile_with_extras():
    records = [
        RetrievalRecord(
            report="Exact profile.",
            positive_findings={"Cardiomegaly", "Pleural Effusion"},
        ),
        RetrievalRecord(
            report="Profile with extra findings.",
            positive_findings={
                "Cardiomegaly",
                "Pleural Effusion",
                "Edema",
                "Atelectasis",
            },
        ),
        RetrievalRecord(
            report="Different profile.",
            positive_findings={"Pneumothorax"},
        ),
    ]
    retriever = IDFReportRetriever(records, top_k=3)
    selected = retriever.retrieve(["Cardiomegaly", "Pleural Effusion"])
    assert selected[0] == "Exact profile."
    assert selected[1] == "Profile with extra findings."
