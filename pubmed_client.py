from typing import List, Dict
from Bio import Entrez


def _configure(email: str):
    if email:
        Entrez.email = email
    Entrez.tool = "pubmed-semantic-search"


def search_pmids(term: str, retmax: int = 200, email: str = "") -> List[str]:
    _configure(email)
    with Entrez.esearch(db="pubmed", term=term, retmax=retmax, sort="relevance", retmode="xml") as handle:
        records = Entrez.read(handle)
    pmids = records.get("IdList", [])
    return list(pmids)


def fetch_pubmed_details(pmids: List[str], email: str = "") -> List[Dict]:
    if not pmids:
        return []
    _configure(email)
    with Entrez.efetch(db="pubmed", id=",".join(pmids), rettype="abstract", retmode="xml") as handle:
        records = Entrez.read(handle)

    articles: List[Dict] = []
    for article in records.get("PubmedArticle", []):
        medline = article.get("MedlineCitation", {})
        art = medline.get("Article", {})
        title = art.get("ArticleTitle", "")
        abstract = art.get("Abstract", {}).get("AbstractText", "")
        if isinstance(abstract, list):
            abstract = "\n".join(str(s) for s in abstract)
        else:
            abstract = str(abstract or "")

        journal = art.get("Journal", {}).get("Title", "")
        pub_date = art.get("Journal", {}).get("JournalIssue", {}).get("PubDate", {})
        year = None
        for key in ("Year", "MedlineDate"):
            if key in pub_date:
                y = str(pub_date[key])
                year = int(y[:4]) if y[:4].isdigit() else None
                break

        pmid = str(medline.get("PMID", ""))
        article_ids = article.get("PubmedData", {}).get("ArticleIdList", []) if "PubmedData" in article else []
        doi = None
        for aid in article_ids:
            if getattr(aid, "attributes", {}).get("IdType") == "doi":
                doi = str(aid)
                break

        authors: List[str] = []
        author_list = art.get("AuthorList", [])
        for a in author_list:
            last = a.get("LastName") or ""
            fore = a.get("ForeName") or a.get("Initials") or ""
            name = (fore + " " + last).strip()
            if name:
                authors.append(name)

        articles.append({
            "pmid": pmid,
            "title": str(title),
            "abstract": abstract,
            "journal": str(journal),
            "year": year,
            "authors": authors,
            "doi": doi,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None,
        })

    return articles
