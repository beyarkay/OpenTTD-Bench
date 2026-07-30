/*
 * OpenTTD-Bench GameScript bridge -- registration.
 *
 * A GameScript, not an AI, and that choice is the whole reason this works:
 *
 *   - GSAdmin.Send() exists only in the GameScript API, so only a GameScript can
 *     talk to the admin port. An AI cannot.
 *   - GSCompanyMode lets a GameScript act *as* a company, and the construction
 *     classes (GSRail, GSRoad, GSVehicle, ...) are available to game scripts as
 *     well as AIs. So a GameScript can both report state and build.
 *
 * That combination means one script is the entire bridge: no AI script, no
 * patched binary, no second communication channel.
 */

class OpenTTDBench extends GSInfo {
    function GetAuthor()      { return "OpenTTD-Bench"; }
    /* Single token, no spaces: OpenTTD's ini reader truncates a [game_scripts]
     * key at the first space, so a name like "OpenTTD-Bench Bridge" is looked up
     * as "OpenTTD-Bench" and silently removed from the list. */
    function GetName()        { return "OpenTTD-Bench-Bridge"; }
    function GetShortName()   { return "OBBR"; }
    function GetDescription() {
        return "Exposes structured game state over the admin port and executes " +
               "benchmark action batches on behalf of a company.";
    }
    function GetVersion()     { return 1; }
    function GetDate()        { return "2026-07-30"; }
    function CreateInstance() { return "OpenTTDBenchBridge"; }
    function GetAPIVersion()  { return "14"; }

    function GetSettings() {
        AddSetting({
            name = "company_id",
            description = "Company the benchmark agent controls",
            min_value = 0,
            max_value = 14,
            easy_value = 0,
            medium_value = 0,
            hard_value = 0,
            custom_value = 0,
            flags = CONFIG_INGAME
        });
        AddSetting({
            name = "log_level",
            description = "Verbosity of bridge logging (0 quiet, 2 verbose)",
            min_value = 0,
            max_value = 2,
            easy_value = 1,
            medium_value = 1,
            hard_value = 1,
            custom_value = 1,
            flags = CONFIG_INGAME
        });
    }
}

RegisterGS(OpenTTDBench());
