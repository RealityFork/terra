// Keep diagnostics safe for a public CI log. Never echo the matching value.
const rules = [
  ['workstation path', /(?:[a-z]:(?:[\\/]+|%5c|%2f)(?:users|work|windows|projects|program files|temp|desktop|documents)(?:[\\/]+|%5c|%2f)|(?<=^|[\s"'=(]|file:\/\/)\/(?:Users|home)\/[\w.-]+\/|\\\\[^\\/\s]+\\(?:users|work)\\|[\\/]AppData[\\/])/i],
  ['local file URL', /file:\/{2,3}[a-z]:(?:[\\/]|%5c)/i],
  ['private key', /-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----/],
  ['credential', /\b(?:(?:gh[pousr]_|github_pat_|npm_)[a-zA-Z0-9_]{28,}|(?:AKIA|ASIA)[A-Z0-9]{16})\b/],
  ['registry token', /:_authToken\s*=\s*(?!\s*\$\{)[^\s"'`]{8,}/],
  ['credential in URL', /https?:\/\/[^/:\s"'<>]+:[^/\s"'<>]+@/i],
];

export function inspectContent(source) {
  const issues = [];
  for (const [kind, pattern] of rules) {
    const match = pattern.exec(source);
    if (match) issues.push({ kind, line: source.slice(0, match.index).split('\n').length });
  }
  return issues;
}

export function forbiddenFile(file) {
  return /(?:^|\/)(?:\.env(?:\.(?!example$)[^/]*)?|\.npmrc|\.netrc|id_(?:rsa|ed25519)|[^/]*\.(?:p12|pfx|key|pem))$/i.test(file);
}
