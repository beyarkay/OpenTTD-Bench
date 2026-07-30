/*
 * OpenTTD-Bench "seat" AI -- registration.
 *
 * This AI plays no game. Its entire purpose is to *exist*, because of a
 * constraint in vanilla OpenTTD that is easy to miss until the closed loop is
 * actually run:
 *
 *   - A GameScript can build on a company's behalf via GSCompanyMode, and only a
 *     GameScript can reach the admin port. That is why the bridge is a
 *     GameScript. See ../game/openttd_bench/info.nut.
 *   - But a dedicated server with no human clients has *no companies at all*.
 *     GSCompanyMode over a non-existent company resolves to COMPANY_INVALID and
 *     every construction call fails.
 *   - Nothing in the GameScript API founds a company, and no console command
 *     does either. Companies are created by a client joining, or by an AI
 *     starting.
 *
 * So the benchmark starts an AI that immediately goes to sleep forever. Founding
 * its company is the whole contribution; the GameScript then acts as that company
 * and does all the work. The alternative -- patching OpenTTD to found a company
 * headlessly -- would mean the benchmark no longer ran against a stock build.
 *
 * It is important that this AI never acts: any decision it made would be a second
 * agent playing the same company, and the benchmark would be measuring the pair.
 */

class OpenTTDBenchSeat extends AIInfo {
    function GetAuthor()      { return "OpenTTD-Bench"; }
    /* Single token for the same reason as the bridge, and so the console command
     * is `start_ai OpenTTD-Bench-Seat` without quoting. */
    function GetName()        { return "OpenTTD-Bench-Seat"; }
    function GetShortName()   { return "OBST"; }
    function GetDescription() {
        return "Founds a company for the OpenTTD-Bench GameScript bridge to act " +
               "as, then does nothing at all. Not a player.";
    }
    function GetVersion()     { return 1; }
    function GetDate()        { return "2026-07-30"; }
    function CreateInstance() { return "OpenTTDBenchSeat"; }
    function GetAPIVersion()  { return "14"; }
    function UseAsRandomAI()  { return false; }
}

RegisterAI(OpenTTDBenchSeat());
