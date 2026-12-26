const PF = "/learn/programming-fundamentals/", ML = "/learn/machine-learning/", DL = "/learn/deep-learning/";
const AI = "/learn/ai-engineering/";
const links = (base: string, s: string) => s.split(" ").map((x) => base + x);
export const STAGES = [
  { id: "python", title: "Python and data foundations", lessons: [...links(PF, "variables functions list dict error-handling"), ML + "data-preprocessing", ML + "exploratory-data-analysis"] },
  { id: "ml", title: "Machine learning basics", lessons: links(ML, "ml-intro supervised unsupervised linear-regression feature-engineering standardization") },
  { id: "llm", title: "LLM and RAG fundamentals", lessons: [DL + "dl-intro", ML + "neural-networks", ...links(AI, "llm-basics embeddings rag evaluating-rag")] },
  { id: "deploy", title: "Deployment", lessons: links(AI, "serving-an-api shipping-safely") },
];
export const PROJECTS = [
  { id: "predictor", title: "Prediction model on a public dataset", rubric: ["README states the problem and data source", "Train and test data are kept separate", "A metric is compared against a simple baseline", "Another person can run it from the instructions"] },
  { id: "rag-app", title: "Deployed question-answering app with retrieval", rubric: ["Answers cite the retrieved passages", "At least 10 test questions with recorded results", "API keys are not in the repository", "A live demo or recorded walkthrough is linked"] },
];
