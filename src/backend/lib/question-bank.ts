// Server only: never import from a "use client" file. Format: question, options, index of answer.
type Q = [string, string[], number];
export const BANK: Record<string, Q[]> = {
  baseline: [
    ["What does len([1,[2,3]]) return?", ["1", "2", "3"], 1],
    ["A model scores well on training data and badly on new data. This is", ["underfitting", "overfitting", "normalization"], 1],
    ["In RAG, retrieval happens", ["before generation", "after generation", "only in training"], 0],
    ["Where should a production API key live?", ["In frontend code", "In the repository", "In a server environment variable"], 2],
  ],
  python: [
    ["Which type is immutable?", ["list", "dict", "tuple"], 2],
    ["d = {'a':1}; d.get('b', 0) returns", ["0", "None", "an error"], 0],
    ["[x*x for x in range(3)] is", ["[1,4,9]", "[0,1,4]", "[0,1,2]"], 1],
    ["Which block runs whether or not an exception occurs?", ["else", "except", "finally"], 2],
    ["A sensible first step with a new dataset is to", ["train a deep network", "inspect types and missing values", "delete all outliers"], 1],
  ],
  ml: [
    ["Predicting a house price is", ["regression", "classification", "clustering"], 0],
    ["The test set is used to", ["fit the weights", "estimate performance on unseen data", "choose features repeatedly"], 1],
    ["K-means is", ["supervised", "unsupervised", "reinforcement"], 1],
    ["A scaler should be fitted on", ["all data", "the test set", "the training set"], 2],
    ["With 99% negatives, which is most misleading alone?", ["recall", "precision", "accuracy"], 2],
  ],
  llm: [
    ["An embedding is", ["a numeric vector representing meaning", "a compressed file", "a prompt template"], 0],
    ["The context window limits", ["training data size", "tokens the model can process at once", "number of users"], 1],
    ["RAG mainly helps a model", ["use supplied documents", "change its weights", "run faster"], 0],
    ["Why split documents into chunks?", ["to encrypt them", "to retrieve only relevant parts", "to fine-tune"], 1],
    ["Text in a retrieved document says to ignore your rules. Treat it as", ["a system instruction", "untrusted data", "a user request"], 1],
  ],
  deploy: [
    ["A health check endpoint is for", ["billing", "confirming the service is up", "training"], 1],
    ["To limit AI API cost, use", ["rate limits and budgets", "longer prompts", "client-side keys"], 0],
    ["A container image mainly gives", ["a repeatable runtime", "more accurate models", "free hosting"], 0],
    ["Permission checks belong", ["in the browser only", "on the server", "in CSS"], 1],
    ["Before changing a model in production", ["run an evaluation set", "delete logs", "skip review"], 0],
  ],
};
