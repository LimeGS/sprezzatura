# Administrative dispatch in Studio

Studio resolves permissions again when a frozen experiment is launched and
when a prior run is cloned, retried, resumed or staged. A previously authorized
creator or a saved plan cannot grant a later caller an administrator role.
Look up the operation in the registered administrative recipes for run actions.
Advertise the same role restriction in the response. Existing stop and cancel
policy remains in place.

Checking only the initial plan and run endpoints left alternate queue paths
open. The additional check costs a recipe lookup at launch and uses a frozen
set of operation IDs for actions. Revisit this design if the registry becomes
mutable. If a replacement policy fails, disable the affected dispatch path
until the regression suite passes with the replacement.
