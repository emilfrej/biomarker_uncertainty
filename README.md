The turnover model has been used to digital twin building and forecasting patients, and has shown some promise. However, if the goal is to build digital twins at some point, we need the model to be able to query the model about predictions we care about such as time-to-progression. We need the predictions to be accurate enough to be useful, and we need to know the uncertainty in those to be calibrated. This appears vastly under-explored given what some people are trying to achieve. This strikes me as we trying to run before we can walk.

**Can we query the model about questions of interest?**

Does the model converge on syntethic data? _currently an issue. Use tools and practices that show you this. Lognormal noise helps and strong priors_ 

Does it converge on actual data? _Patient data is currently excluded because it doesn't work with the model_. _Seems to be a scale issue when PSA changes drastically_

It doesn't directly make predictions about progression. _Progression isn't modeled directly. Joint PSA and TTP models do exists however._

**What is the uncertainty in our predictions?**
\
How do we adequately propagate uncertainty into predictions. _Residual noise, parameter uncertainties, uncertainty over different mechanisms._

Is our uncertainty calibrated? Are predictions biased? Are they over- or under confident.

**Can we meaningfully predict patient trajectories?**

Ideally we would like to predict what would happen to a patient if something else was done. We don't get counterfactuals, but at least we would like to show that the same mechanistic model generalizes across different patients and treatment types. _What tools do we measure performance with? What kind of leave future out?_

_If performance is inadequate, how we improve mechanism, noise-assumptions, integrating other patients._
