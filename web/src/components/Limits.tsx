export function Limits() {
  return (
    <article className="page prose">
      <h1>Limits</h1>
      <p className="lede">
        Breaking Point measures how <em>fragile</em> an argument is, given the trust you put in. It does not measure
        truth.
      </p>
      <ul className="limits">
        <li>
          <strong>Outputs are only as good as the trust scores.</strong> Every number is conditional on the values
          entered for each study and each shared flaw. Change them and the verdict changes. Use it for "what if",
          not as an oracle.
        </li>
        <li>
          <strong>Coherent logic only.</strong> Evidence can only support. There are no NOT gates and no "this study
          contradicts that claim" links, so a study holding can never make the conclusion less likely. Arguments that
          weigh evidence for and against are out of scope.
        </li>
        <li>
          <strong>The shock model is one choice among several.</strong> Correlation is modelled as common-cause
          shocks (one flaw breaks every study in a group). Other dependence models (for example graded or partial
          dependence) would give different numbers. Shocks are calibrated so each study's overall trust is unchanged,
          which caps how large a shock can be.
        </li>
        <li>
          <strong>"Failed" means observed to be wrong.</strong> Marking a study failed conditions on that observation.
          With shared flaws, that also makes the study's group-mates more suspect, which is usually what you want, and
          can occasionally make learning that another study holds point the blame elsewhere.
        </li>
        <li>
          <strong>Structure is your judgement.</strong> Which claims need which studies, and whether a line needs all
          or some of its evidence, are modelling choices the tool takes as given.
        </li>
        <li>
          <strong>Large maps fall back to sampling.</strong> If the exact diagram grows past 200,000 nodes, figures
          become Monte Carlo estimates with 95% intervals, and only cut sets of up to four studies are listed.
        </li>
        <li>
          <strong>The demo is fictional.</strong> Zentrolin, its studies, labs and panels do not exist. A template for
          a real debate is in the repository, with every value left for you to fill in from sources.
        </li>
      </ul>
    </article>
  );
}
